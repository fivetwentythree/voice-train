"""Shared constants, typed schemas, and serialization helpers across all voice_train stages.

All pinned upstream identifiers and architectural limits in this module are verified
against raw upstream sources in `docs/phase0_gguf_feasibility_report.md`.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

# ---------------------------------------------------------------------------
# Phase 0 audited upstream pins & invariants
# ---------------------------------------------------------------------------

PINNED_BASE_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
PINNED_BASE_MODEL_REV = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
PINNED_TRANSFORMERS_VERSION = "5.27.0"
PINNED_TRANSCRIBE_CPP_REPO = "https://github.com/handy-computer/transcribe.cpp.git"
PINNED_TRANSCRIBE_CPP_COMMIT = "fcdf11ce393741db1bf7a84c9d3b6d74c6684866"
PINNED_HEX_REPO = "https://github.com/anomalyco/hex.git"
PINNED_HEX_COMMIT = "0bc0d8db1405de272ee18320728a89ab95e9ddcc"
PINNED_HEX_TRANSCRIBE_CPP_COMMIT = "5c01a045f55ba0068b61f1a82a2628aa7bf8919f"

SAMPLE_RATE = 16000
CHANNELS = 1
NUM_MEL_BINS = 128
MODEL_MAX_AUDIO_CLIP_SEC = 35.0
# Training strictly rejects multi-chunk audio (`processing_cohere_asr_v2.py:247-252`).
MAX_TRAINING_CLIP_SEC = 28.0
MIN_TRAINING_CLIP_SEC = 1.0

# Exact converter invariants (`transcribe.cpp/scripts/convert-cohere_v2.py`)
EXPECTED_CONVERTER_FLOAT_TENSORS = 913
EXPECTED_GGUF_TOTAL_TENSORS = 915  # 913 mapped + 2 generated frontend buffers
CONVERTER_SKIP_SUFFIXES: tuple[str, ...] = (".num_batches_tracked",)
CONVERTER_SKIP_EXACT: frozenset[str] = frozenset(
    {"preprocessor.featurizer.fb", "preprocessor.featurizer.window"}
)

# Exact quant presets supported by transcribe-quantize AND importable by Hex.
# Note: BF16 is rejected by Hex; Q5_K_S does not exist in transcribe.cpp.
SUPPORTED_QUANT_PRESETS: tuple[str, ...] = ("F16", "Q8_0", "Q5_K_M")
LABS_REQUIRED_QUANT_PRESETS: frozenset[str] = frozenset({"Q5_K_M", "Q4_K_M", "Q6_K"})
SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)
SUPPORTED_TRANSCRIPT_MODES: tuple[str, ...] = ("verbatim", "clean")

# Preserved verbatim from CohereLabs/cohere-transcribe-2.0-nano processor_config.json
# because transformers==5.27.0 ProcessorMixin.save_pretrained() drops these two keys.
BASE_PROMPT_TEMPLATE: list[str] = [
    "\u2581",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|pnc|>",
    "<|{transcript_mode}|>",
    "<|{language}|>",
]
BASE_PROMPT_SLOTS: dict[str, Any] = {
    "language": {
        "values": list(SUPPORTED_LANGUAGES),
        "default": None,
        "auto": "unklang",
    },
    "transcript_mode": {
        "values": list(SUPPORTED_TRANSCRIPT_MODES),
        "default": "verbatim",
    },
}

SplitName = Literal["train", "val", "test", "unassigned"]
SpeakerTag = Literal["target", "replay"]
ErrorCategory = Literal[
    "oov_replacement_candidate",
    "acoustic_accent_miss",
    "insertion_deletion",
    "punctuation_casing_only",
]
CollisionRisk = Literal["low", "medium", "high"]
GoNoGoRecommendation = Literal[
    "GO_FINETUNE",
    "TRY_HEX_REPLACEMENTS_FIRST",
    "INSUFFICIENT_DATA",
]


class SplitLeakageError(ValueError):
    """Raised when session, file, exact-text, or phrase leakage crosses dataset splits."""


# ---------------------------------------------------------------------------
# Canonical text normalization helpers
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s']", flags=re.UNICODE)
_EDGE_APOSTROPHE_RE = re.compile(r"(?<!\w)'+|'+(?!\w)")


def normalize_transcript_for_eval(text: str) -> str:
    """Normalize text for WER/CER evaluation (NFKC, casefold, punctuation stripped)."""
    s = unicodedata.normalize("NFKC", text).casefold()
    # Replace hyphens/slashes with spaces before stripping punctuation so compound words separate cleanly
    s = s.replace("-", " ").replace("/", " ").replace("\u2014", " ").replace("\u2013", " ")
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = _PUNCT_STRIP_RE.sub(" ", s)
    s = _EDGE_APOSTROPHE_RE.sub(" ", s)
    s = s.replace("_", " ")
    return _WHITESPACE_RE.sub(" ", s).strip()


def normalize_for_leakage_hash(text: str) -> str:
    """Strict canonical text form used for cross-split exact & n-gram leakage detection."""
    norm = normalize_transcript_for_eval(text)
    return norm.replace("'", "")


def compute_text_hash(text: str) -> str:
    """Deterministic SHA-256 hex digest of leakage-normalized text."""
    return hashlib.sha256(normalize_for_leakage_hash(text).encode("utf-8")).hexdigest()[:16]


def compute_file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def hex_custom_model_id(sha256_hex: str) -> str:
    """Exact Hex custom model ID format (`custom_models.rs:60-89`): `custom-` + 16 lowercase hex."""
    cleaned = sha256_hex.strip().lower()
    if len(cleaned) < 16 or not all(c in "0123456789abcdef" for c in cleaned[:16]):
        raise ValueError(f"Expected >= 16 hex chars for SHA-256 digest, got: {sha256_hex!r}")
    return f"custom-{cleaned[:16]}"


# ---------------------------------------------------------------------------
# Stage 1–5 shared dataclass contracts
# ---------------------------------------------------------------------------


@dataclass
class AudioQCReport:
    path: str
    duration_s: float
    sample_rate: int
    channels: int
    rms_dbfs: float
    peak_dbfs: float
    clipped_fraction: float
    snr_estimate_db: float
    silence_ratio: float
    dc_offset: float
    passed: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class UtteranceRecord:
    utterance_id: str
    session_id: str
    source_audio: str
    wav_path: str
    start_s: float
    end_s: float
    duration_s: float
    raw_pre_transcript: str = ""
    reference_text: str = ""
    normalized_text: str = ""
    text_hash: str = ""
    split: SplitName = "unassigned"
    language: str = "en"
    transcript_mode: str = "verbatim"
    speaker_tag: SpeakerTag = "target"
    qc_passed: bool = True

    def __post_init__(self) -> None:
        if self.reference_text and not self.normalized_text:
            self.normalized_text = normalize_transcript_for_eval(self.reference_text)
        if self.reference_text and not self.text_hash:
            self.text_hash = compute_text_hash(self.reference_text)


@dataclass
class ErrorPairClassification:
    ref_phrase: str
    hyp_phrase: str
    count: int
    category: ErrorCategory
    collision_risk: CollisionRisk
    safe_for_hex_replacement: bool
    rationale: str


@dataclass
class BaselineReport:
    num_utterances: int
    total_duration_s: float
    raw_wer: float
    raw_cer: float
    normalized_wer: float
    normalized_cer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    category_counts: dict[str, int]
    estimated_wer_after_hex_replacements: float
    wer_reduction_from_hex_replacements: float
    hex_replacement_candidates: list[dict[str, str]]
    classified_errors: list[ErrorPairClassification]
    recommendation: GoNoGoRecommendation
    rationale: str
    per_utterance: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TrainingConfig:
    base_model_id: str = PINNED_BASE_MODEL_ID
    base_model_revision: str = PINNED_BASE_MODEL_REV
    language: str = "en"
    transcript_mode: str = "verbatim"
    # LoRA & selective freezing (SOTA single-speaker anti-forgetting defaults)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_rslora: bool = True
    lora_scope: Literal["encoder_and_decoder", "encoder_only", "decoder_only"] = (
        "encoder_and_decoder"
    )
    include_projector_lora: bool = True
    freeze_subsampler: bool = True
    freeze_encoder_layers: int = 8  # Freeze layers 0..7, keeping CTC layer 8 aligned
    freeze_conv_modules: bool = True
    freeze_alignment_head: bool = True
    # Regularization & replay
    spec_augment_enabled: bool = True
    spec_freq_mask_param: int = 18
    spec_num_freq_masks: int = 2
    spec_time_mask_ratio: float = 0.05
    spec_num_time_masks: int = 2
    speed_perturb_enabled: bool = True
    speed_perturb_factors: tuple[float, ...] = (0.95, 1.0, 1.05)
    gain_jitter_db: float = 3.0
    replay_ratio: float = 0.15
    label_smoothing: float = 0.0
    # A100 optimization & batching
    attn_implementation: Literal["sdpa", "flash_attention_2", "eager"] = "sdpa"
    bf16: bool = True
    tf32: bool = True
    gradient_checkpointing: bool = False
    learning_rate: float = 1.5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    num_epochs: int = 6
    batch_size: int = 8
    grad_accum_steps: int = 2
    eval_every_epochs: float = 0.5
    early_stopping_patience: int = 3
    max_audio_sec: float = MAX_TRAINING_CLIP_SEC
    seed: int = 42
    output_dir: str = "runs/lora"


@dataclass
class ExportManifest:
    merged_checkpoint_dir: str
    normalized_tensor_count: int
    all_tensors_bf16: bool
    bf16_gguf_path: str
    quantized_ggufs: dict[str, str]
    sha256_by_quant: dict[str, str]
    expected_hex_model_ids: dict[str, str]
    labs_required_by_quant: dict[str, bool]
    hex_instructions_path: str
    transcribe_cpp_commit: str = PINNED_TRANSCRIBE_CPP_COMMIT
    transformers_version: str = PINNED_TRANSFORMERS_VERSION


@dataclass
class DeploymentGateConfig:
    # Block if personal test WER or CER does not strictly improve over stock
    min_wer_improvement: float = 0.001
    min_cer_improvement: float = 0.001
    # Block if general-speech WER regresses beyond tolerance (0.005 = 0.5 WER points)
    max_general_wer_regression: float = 0.005
    # Block if quantized GGUF drifts >= 0.5 WER points vs PyTorch fine-tuned model
    max_quant_wer_drift: float = 0.005
    # Block if end-to-end local Hex CLI RTF exceeds threshold
    max_end_to_end_cli_rtf: float = 0.50


@dataclass
class QuantBenchmarkResult:
    quant: str
    gguf_path: str
    hex_model_id: str
    personal_wer: float
    personal_cer: float
    general_wer: float | None
    wer_drift_vs_pytorch: float
    end_to_end_cli_rtf: float | None
    labs_required: bool
    parity_passed: bool
    rtf_passed: bool | None
    passed: bool


@dataclass
class DeploymentGateReport:
    stock_personal_wer: float
    stock_personal_cer: float
    finetuned_pytorch_personal_wer: float
    finetuned_pytorch_personal_cer: float
    stock_general_wer: float
    finetuned_pytorch_general_wer: float
    wer_improved: bool
    cer_improved: bool
    general_regression_ok: bool
    quant_results: list[QuantBenchmarkResult]
    recommended_quant: str | None
    overall_passed: bool
    blocking_reasons: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# JSON / JSONL I/O utilities
# ---------------------------------------------------------------------------


def to_serializable(obj: Any) -> Any:
    """Recursively convert dataclasses and Paths to JSON-serializable primitives."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_serializable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_serializable(v) for v in obj]
    return obj


def save_json(obj: Any, path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(to_serializable(obj), indent=2, ensure_ascii=False) + "\n")
    return dest


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_utterances_jsonl(records: list[UtteranceRecord], path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(to_serializable(rec), ensure_ascii=False) + "\n")
    return dest


def read_utterances_jsonl(path: str | Path) -> list[UtteranceRecord]:
    records: list[UtteranceRecord] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            records.append(UtteranceRecord(**data))
    return records
