"""Programmatically build the foolproof Google Colab Pro (A100) personalization notebook.

The notebook is generated (never hand-edited) so it stays synchronized with the
locked CLI contracts in :mod:`voice_train.contracts`.  ``nbformat`` is a core
dependency, so this module imports cleanly in the local ``[dev]`` environment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat import NotebookNode

__all__ = ["build_colab_notebook", "main", "write_colab_notebook"]

DEFAULT_NOTEBOOK_PATH = Path("notebooks/cohere_transcribe_personalize_colab.ipynb")

_HEADER_MARKDOWN = """\
# Personalize Cohere Transcribe 2.0 Nano for your own voice

This notebook turns your own recordings into a personal speech model that runs locally in
**Hex by Anomaly** on your Mac. Everything runs in Google Colab on an A100 GPU; you only need
to click **Runtime → Run all**, fill in a few boxes, and review one spreadsheet.

## What you need before starting

1. **Google Colab Pro with an A100 GPU runtime**
   (`Runtime → Change runtime type → A100 GPU`; the first cell stops if you are not on one).
2. **Google Drive with at least 5 GB free** - recordings, checkpoints and exported models are
   saved there so a disconnect never loses your work.
3. **Three or more separate real-microphone recording sessions** - record in different rooms
   or at different times, ideally 5-20 minutes total. More diverse sessions = a better model.
4. Your recordings as WAV/MP3/M4A/FLAC files inside one Drive folder.

## Expected runtime

- Setup and builds: ~10-15 minutes
- Audio preparation and review: ~10 minutes of your time
- LoRA fine-tuning: ~30-60 minutes on an A100
- Export, quantization and deployment checks: ~15-20 minutes

> You will be asked to review a spreadsheet of transcripts once. Fix only the words that are
> wrong (or mark a row `drop=1`) and save it back to Drive, then continue.
"""

_CELL_0 = """\
#@title 0) Setup, GPU check, Google Drive mount & transcribe.cpp build { display-mode: "form" }
REPO_URL = "https://github.com/fivetwentythree/voice-train.git"  #@param {type:"string"}
REPO_BRANCH = "main"  #@param {type:"string"}
DRIVE_ROOT = "/content/drive/MyDrive/voice-train"  #@param {type:"string"}
RAW_AUDIO_DIR = "/content/drive/MyDrive/voice-train/raw_recordings"  #@param {type:"string"}
LANGUAGE = "en"  #@param ["en", "de", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "zh", "ar", "el", "vi"]
TRANSCRIPT_MODE = "verbatim"  #@param ["verbatim", "clean"]
TRANSCRIBE_CPP_COMMIT = "fcdf11ce393741db1bf7a84c9d3b6d74c6684866"  #@param {type:"string"}

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd, **kwargs):
    cmd = [str(part) for part in cmd]
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, **kwargs)


!nvidia-smi

import torch

assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > A100 GPU"
assert torch.cuda.get_device_capability()[0] >= 8, "An A100 (SM80) or newer GPU is required"
assert torch.cuda.is_bf16_supported(), "This GPU does not support BF16"

from google.colab import drive

drive.mount("/content/drive")
DRIVE = Path(DRIVE_ROOT)
DRIVE.mkdir(parents=True, exist_ok=True)

# Canonical shared paths defined once in Cell 0 so resuming from ANY cell after a
# Colab disconnect (run Cell 0 -> resume Cell N) never raises NameError or drifts config.
WORK_DIR = str(DRIVE / "stage2_work")
REVIEW_CSV = Path(WORK_DIR) / "review_transcripts.csv"
SPLITS_DIR = str(DRIVE / "splits")
RUN_DIR = DRIVE / "runs" / "lora"
ADAPTER_DIR = str(RUN_DIR / "best_adapter")
EXPORT_DIR = str(DRIVE / "export")

WORK = Path("/content/voice-train")
if not WORK.exists():
    run(["git", "clone", "--branch", REPO_BRANCH, REPO_URL, WORK])
else:
    run(["git", "-C", WORK, "fetch", "origin", REPO_BRANCH])
    run(["git", "-C", WORK, "checkout", REPO_BRANCH])
    run(["git", "-C", WORK, "pull", "--ff-only", "origin", REPO_BRANCH])
os.chdir(WORK)

!pip install -q -e ".[colab]"
!pip install -q "transformers==5.27.0"

TRANSCRIBE_CPP = Path("/content/transcribe.cpp")
if not TRANSCRIBE_CPP.exists():
    run(["git", "clone", "https://github.com/handy-computer/transcribe.cpp.git", TRANSCRIBE_CPP])
run(["git", "-C", TRANSCRIBE_CPP, "checkout", TRANSCRIBE_CPP_COMMIT])
run([
    "cmake", "-S", TRANSCRIBE_CPP, "-B", TRANSCRIBE_CPP / "build",
    "-DTRANSCRIBE_BUILD_TOOLS=ON",
    "-DTRANSCRIBE_BUILD_EXAMPLES=ON",
    "-DCMAKE_BUILD_TYPE=Release",
])
run([
    "cmake", "--build", TRANSCRIBE_CPP / "build",
    "--target", "transcribe-quantize", "transcribe-cli", "-j",
])
print("Setup complete. Both transcribe-quantize and transcribe-cli were built.")
"""

_CELL_1 = """\
#@title 1) Stage 1: Pre-flight audio QC & zero-shot baseline Go/No-Go gate
BASELINE_MANIFEST = ""  #@param {type:"string"}
BASELINE_REVIEW_COMPLETE = False  #@param {type:"boolean"}
STOP_IF_NO_GO = True  #@param {type:"boolean"}

from voice_train.dataset_pipeline import ingest_reviewed_csv

STAGE1 = DRIVE / "stage1"
STAGE1.mkdir(parents=True, exist_ok=True)

# 1a) Pre-flight audio QC (clipping, silence, SNR, DC offset, sample rate).
QC_JSON = STAGE1 / "audio_qc.json"
run([
    sys.executable, "-m", "voice_train.audio_qc",
    "--input-dir", RAW_AUDIO_DIR,
    "--output", str(QC_JSON),
])

# 1b) Prepare & verify reference transcripts for the baseline real-mic check when no
#     pre-reviewed BASELINE_MANIFEST is supplied.
BASELINE_DIR = STAGE1 / "baseline"
baseline_manifest_path = BASELINE_MANIFEST
if not baseline_manifest_path:
    baseline_work = STAGE1 / "baseline_work"
    baseline_raw_manifest = baseline_work / "manifest_raw.jsonl"
    baseline_review_csv = baseline_work / "review_transcripts.csv"
    if not baseline_review_csv.exists():
        run([
            sys.executable, "-m", "voice_train.dataset_pipeline", "prepare",
            "--input-dir", RAW_AUDIO_DIR,
            "--work-dir", str(baseline_work),
            "--language", LANGUAGE,
            "--transcript-mode", TRANSCRIPT_MODE,
            "--pretranscribe",
        ])
    if not BASELINE_REVIEW_COMPLETE:
        print("\\nBaseline review spreadsheet ready:", baseline_review_csv)
        print("Open it in Google Sheets, correct ONLY the words stock got wrong (so we can")
        print("score stock WER accurately), save it, set BASELINE_REVIEW_COMPLETE = True above,")
        print("and re-run this cell.")
        raise SystemExit("Paused for baseline reference review.")
    baseline_eval = STAGE1 / "baseline_eval.jsonl"
    ingest_reviewed_csv(baseline_raw_manifest, baseline_review_csv, baseline_eval)
    baseline_manifest_path = str(baseline_eval)

run([
    sys.executable, "-m", "voice_train.baseline",
    "--manifest", baseline_manifest_path,
    "--output-dir", str(BASELINE_DIR),
    "--language", LANGUAGE,
    "--transcript-mode", TRANSCRIPT_MODE,
])

report = json.loads((BASELINE_DIR / "baseline_report.json").read_text())
print("Raw WER/CER:       ", report["raw_wer"], report["raw_cer"])
print("Normalized WER/CER:", report["normalized_wer"], report["normalized_cer"])
print("Acoustic misses:   ", report["category_counts"].get("acoustic_accent_miss", 0))
print("OOV candidates:    ", report["category_counts"].get("oov_replacement_candidate", 0))
print("WER after Hex replacements:", report["estimated_wer_after_hex_replacements"])
print("Candidate Hex replacements:", json.dumps(report["hex_replacement_candidates"], indent=2))

recommendation = report["recommendation"]
if recommendation == "GO_FINETUNE":
    print("\\n>>> GO_FINETUNE: fine-tuning is the right next step. <<<")
elif recommendation == "TRY_HEX_REPLACEMENTS_FIRST":
    print("\\n>>> TRY_HEX_REPLACEMENTS_FIRST: add the suggested replacements in Hex first. <<<")
else:
    print("\\n>>> INSUFFICIENT_DATA: record more/cleaner audio before continuing. <<<")

if STOP_IF_NO_GO and recommendation != "GO_FINETUNE":
    raise SystemExit("Stopping at the Go/No-Go gate. Set STOP_IF_NO_GO = False to continue anyway.")
"""

_CELL_2 = """\
#@title 2) Stage 2a: Normalize audio, Silero VAD slicing & stock pre-transcription
MAX_CLIP_SEC = 28.0  #@param {type:"number"}
OVERWRITE_EXISTING_PREPARE = False  #@param {type:"boolean"}

# Converts to 16 kHz mono WAV, slices with Silero VAD (vad_backend="auto", <= 28 s)
# and pre-transcribes every clip with the stock model. Never overwrites an existing
# human-reviewed spreadsheet unless OVERWRITE_EXISTING_PREPARE = True.
if REVIEW_CSV.exists() and not OVERWRITE_EXISTING_PREPARE:
    print("Preserving existing review spreadsheet (set OVERWRITE_EXISTING_PREPARE = True to rebuild):")
    print(" ", REVIEW_CSV)
else:
    run([
        sys.executable, "-m", "voice_train.dataset_pipeline", "prepare",
        "--input-dir", RAW_AUDIO_DIR,
        "--work-dir", WORK_DIR,
        "--language", LANGUAGE,
        "--transcript-mode", TRANSCRIPT_MODE,
        "--max-clip-sec", str(MAX_CLIP_SEC),
        "--pretranscribe",
    ])

print("\\nReview file:", REVIEW_CSV)
print("Open it in Google Sheets, fix ONLY incorrect words (or set drop=1 on a bad row),")
print("save it back to the same Drive path, then tick REVIEW_COMPLETE = True in Cell 3.")
"""

_CELL_3 = """\
#@title 3) Stage 2b: Ingest human review, session split & leakage guard
REVIEW_COMPLETE = False  #@param {type:"boolean"}
SPLIT_SEED = 42  #@param {type:"integer"}
REPLAY_COUNT = 200  #@param {type:"integer"}
GENERAL_EVAL_COUNT = 100  #@param {type:"integer"}

from voice_train import dataset_pipeline
from voice_train.contracts import SplitLeakageError

if not REVIEW_COMPLETE:
    raise SystemExit(
        "Paused for human transcript review: edit review_transcripts.csv in Google Sheets, "
        "save it to Drive, set REVIEW_COMPLETE = True in Cell 3, then run from here."
    )

# Ingest the corrected spreadsheet in-process so SplitLeakageError is caught directly;
# no session, file, exact transcript or overlapping phrase can cross train/val/test.
try:
    rc = dataset_pipeline.main([
        "split",
        "--manifest", str(Path(WORK_DIR) / "manifest_raw.jsonl"),
        "--review-csv", str(REVIEW_CSV),
        "--out-dir", SPLITS_DIR,
        "--seed", str(SPLIT_SEED),
    ])
    if rc != 0:
        raise SystemExit(f"dataset_pipeline split exited with status {rc}")
except SplitLeakageError as exc:
    raise SystemExit(f"Leakage detected between splits - fix the data before training: {exc}")

# Cache a disjoint general-speech replay set + general eval check set on Drive.
from voice_train.replay import prepare_replay_and_general_eval

replay_records, general_eval_records = prepare_replay_and_general_eval(
    DRIVE / "replay_cache", replay_count=REPLAY_COUNT, eval_count=GENERAL_EVAL_COUNT
)
print(f"Replay utterances: {len(replay_records)} | general eval: {len(general_eval_records)}")
"""

_CELL_4 = """\
#@title 4) Mandatory pre-training GGUF smoke gate
SMOKE_WORK_DIR = "/content/drive/MyDrive/voice-train/smoke_work"  #@param {type:"string"}
SMOKE_CHECKPOINT_DIR = ""  #@param {type:"string"}
DOWNLOAD_STOCK_FOR_SMOKE = True  #@param {type:"boolean"}

# Verifies transcribe-quantize + transcribe-cli execute, the transformers==5.27.0 shim
# passes self-tests, and a full save -> normalize -> convert -> quantize(Q8_0) round-trip
# succeeds BEFORE spending A100 training time.
smoke_cmd = [
    sys.executable, "-m", "voice_train.export_gguf", "smoke-test",
    "--transcribe-cpp-dir", str(TRANSCRIBE_CPP),
    "--work-dir", SMOKE_WORK_DIR,
    "--require-round-trip",
]
if SMOKE_CHECKPOINT_DIR:
    smoke_cmd += ["--checkpoint-dir", SMOKE_CHECKPOINT_DIR]
elif DOWNLOAD_STOCK_FOR_SMOKE:
    smoke_cmd.append("--download-stock")
run(smoke_cmd)
print("Smoke gate passed: full save -> normalize -> convert -> quantize verified.")
"""

_CELL_5 = """\
#@title 5) Stage 3: Anti-forgetting A100 bf16 LoRA fine-tuning
NUM_EPOCHS = 6  #@param {type:"integer"}
LEARNING_RATE = 0.00015  #@param {type:"number"}
BATCH_SIZE = 8  #@param {type:"integer"}
GRAD_ACCUM = 2  #@param {type:"integer"}
LORA_RANK = 16  #@param {type:"integer"}
FREEZE_ENCODER_LAYERS = 8  #@param {type:"integer"}
REPLAY_RATIO = 0.15  #@param {type:"number"}
RESUME_FROM_DRIVE = True  #@param {type:"boolean"}

train_cmd = [
    sys.executable, "-m", "voice_train.train_lora",
    "--train-manifest", str(Path(SPLITS_DIR) / "train.jsonl"),
    "--val-manifest", str(Path(SPLITS_DIR) / "val.jsonl"),
    "--replay-manifest", str(DRIVE / "replay_cache" / "replay_train.jsonl"),
    "--replay-ratio", str(REPLAY_RATIO),
    "--output-dir", str(RUN_DIR),
    "--epochs", str(NUM_EPOCHS),
    "--lr", str(LEARNING_RATE),
    "--batch-size", str(BATCH_SIZE),
    "--grad-accum", str(GRAD_ACCUM),
    "--lora-r", str(LORA_RANK),
    "--freeze-encoder-layers", str(FREEZE_ENCODER_LAYERS),
    "--language", LANGUAGE,
    "--transcript-mode", TRANSCRIPT_MODE,
]
if RESUME_FROM_DRIVE:
    train_cmd.append("--resume")
run(train_cmd)
print("Checkpoints and best_adapter/ were saved straight to Google Drive:", RUN_DIR)
"""

_CELL_6 = """\
#@title 6) Stage 4: Merge adapter, BF16 export, GGUF conversion & Hex packaging
QUANTS = "F16 Q8_0 Q5_K_M"  #@param ["F16 Q8_0 Q5_K_M", "Q8_0", "F16", "Q8_0 Q5_K_M"]
MODEL_VARIANT = "cohere-transcribe-2.0-nano"  #@param {type:"string"}

run([
    sys.executable, "-m", "voice_train.export_gguf", "export",
    "--base-model-id", "CohereLabs/cohere-transcribe-2.0-nano",
    "--adapter-dir", ADAPTER_DIR,
    "--output-dir", EXPORT_DIR,
    "--transcribe-cpp-dir", str(TRANSCRIBE_CPP),
    "--quants", *QUANTS.split(),
    "--variant", MODEL_VARIANT,
])
print("Exported F16/Q8_0/Q5_K_M GGUFs, SHA-256 digests, custom-<16hex> IDs and")
print("HEX_INSTALL_INSTRUCTIONS.md to:", EXPORT_DIR)
"""

_CELL_7 = """\
#@title 7) Stage 5: Blocking deployment gate & Mac Hex download
MAX_QUANT_DRIFT = 0.005  #@param {type:"number"}
MAX_GENERAL_REGRESSION = 0.005  #@param {type:"number"}
MAX_RTF = 0.5  #@param {type:"number"}

from dataclasses import replace

import soundfile as sf
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

from voice_train.contracts import (
    PINNED_BASE_MODEL_ID,
    PINNED_BASE_MODEL_REV,
    load_json,
    read_utterances_jsonl,
    save_json,
    write_utterances_jsonl,
)
from voice_train.export_gguf import _find_built_binary
from voice_train.verify import benchmark_transcribe_cli


def transcribe_pytorch(model_source, records, revision=None):
    kw = {"revision": revision} if revision else {}
    proc = AutoProcessor.from_pretrained(model_source, **kw)
    mdl = CohereAsrV2ForConditionalGeneration.from_pretrained(
        model_source, dtype=torch.bfloat16, **kw
    ).to("cuda").eval()
    mdl_dtype = getattr(mdl, "dtype", torch.bfloat16)
    hyps = []
    for rec in records:
        audio, sr = sf.read(rec.wav_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        rec_lang = rec.language or LANGUAGE
        inputs = proc.apply_transcription_request(
            audio=audio,
            language=rec_lang,
            transcript_mode=TRANSCRIPT_MODE,
            tokenize=True,
            return_tensors="pt",
        )
        chunk_idx = inputs.pop("audio_chunk_index", None)
        moved = {
            k: (
                v.to("cuda", dtype=mdl_dtype)
                if torch.is_floating_point(v)
                else v.to("cuda")
            )
            for k, v in inputs.items()
            if hasattr(v, "to")
        }
        with torch.no_grad():
            gen = mdl.generate(**moved)
        if chunk_idx is not None:
            dec = proc.decode(gen, skip_special_tokens=True, audio_chunk_index=chunk_idx)
            text = dec[0] if isinstance(dec, list) else dec
        else:
            text = proc.decode(gen[0], skip_special_tokens=True)
        hyps.append(str(text).strip())
    del mdl
    torch.cuda.empty_cache()
    return hyps


STAGE5 = DRIVE / "stage5"
STAGE5.mkdir(parents=True, exist_ok=True)
test_records = read_utterances_jsonl(Path(SPLITS_DIR) / "test.jsonl")
general_records = read_utterances_jsonl(DRIVE / "replay_cache" / "general_eval.jsonl")
general_lang = general_records[0].language if general_records else "en"
export_manifest = load_json(Path(EXPORT_DIR) / "export_manifest.json")
transcribe_cli_bin = _find_built_binary(TRANSCRIBE_CPP / "build", "transcribe-cli")

print("Evaluating stock PyTorch vs fine-tuned PyTorch vs exported GGUFs...")
stock_personal_hyps = transcribe_pytorch(
    PINNED_BASE_MODEL_ID, test_records, revision=PINNED_BASE_MODEL_REV
)
stock_general_hyps = transcribe_pytorch(
    PINNED_BASE_MODEL_ID, general_records, revision=PINNED_BASE_MODEL_REV
)
ft_personal_hyps = transcribe_pytorch(export_manifest["merged_checkpoint_dir"], test_records)
ft_general_hyps = transcribe_pytorch(export_manifest["merged_checkpoint_dir"], general_records)

quant_evals = []
for quant, gguf_path in export_manifest["quantized_ggufs"].items():
    p_bench = benchmark_transcribe_cli(
        test_records, gguf_path, transcribe_cli_bin, language=LANGUAGE, transcript_mode=TRANSCRIPT_MODE
    )
    g_bench = benchmark_transcribe_cli(
        general_records,
        gguf_path,
        transcribe_cli_bin,
        language=general_lang,
        transcript_mode=TRANSCRIPT_MODE,
    )
    quant_evals.append({
        "quant": quant,
        "gguf_path": gguf_path,
        "hex_model_id": export_manifest["expected_hex_model_ids"][quant],
        "sha256": export_manifest["sha256_by_quant"][quant],
        "personal_hyps": p_bench["hypotheses"],
        "general_hyps": g_bench["hypotheses"],
        "end_to_end_cli_rtf": p_bench["end_to_end_cli_rtf"],
    })

EVAL_BUNDLE = STAGE5 / "eval_results.json"
save_json(
    {
        "stock_personal_refs": [r.reference_text for r in test_records],
        "stock_personal_hyps": stock_personal_hyps,
        "ft_pytorch_personal_hyps": ft_personal_hyps,
        "stock_general_refs": [r.reference_text for r in general_records],
        "stock_general_hyps": stock_general_hyps,
        "ft_pytorch_general_hyps": ft_general_hyps,
        "quant_evals": quant_evals,
    },
    EVAL_BUNDLE,
)

GATE_DIR = STAGE5 / "gate"
# Compares stock PyTorch vs fine-tuned PyTorch vs F16/Q8_0/Q5_K_M GGUFs on unseen
# sessions + general speech, enforces < 0.5 WER-point quantization parity and blocks on failure.
run([
    sys.executable, "-m", "voice_train.verify", "gate",
    "--eval-bundle", str(EVAL_BUNDLE),
    "--output-dir", str(GATE_DIR),
    "--max-quant-drift", str(MAX_QUANT_DRIFT),
    "--max-general-regression", str(MAX_GENERAL_REGRESSION),
    "--max-rtf", str(MAX_RTF),
])

gate = load_json(GATE_DIR / "deployment_gate_report.json")
print("Blocking reasons:", gate.get("blocking_reasons", []))
rec_quant = gate["recommended_quant"]
print("Recommended GGUF:", rec_quant)

# Assemble a self-contained Mac package with the passing GGUFs, instructions, and portable test set.
PACKAGE_DIR = STAGE5 / "hex_package"
if PACKAGE_DIR.exists():
    shutil.rmtree(PACKAGE_DIR)
PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
clips_dir = PACKAGE_DIR / "test_clips"
clips_dir.mkdir(parents=True, exist_ok=True)

portable_test = []
for idx, rec in enumerate(test_records):
    clip_name = f"{idx:04d}_{Path(rec.wav_path).name}"
    shutil.copy2(rec.wav_path, clips_dir / clip_name)
    portable_test.append(replace(rec, wav_path=f"test_clips/{clip_name}"))
write_utterances_jsonl(portable_test, PACKAGE_DIR / "test.jsonl")

for q_entry in gate.get("quant_results", []):
    if q_entry.get("passed"):
        shutil.copy2(q_entry["gguf_path"], PACKAGE_DIR / Path(q_entry["gguf_path"]).name)
for src in (
    Path(EXPORT_DIR) / "HEX_INSTALL_INSTRUCTIONS.md",
    Path(EXPORT_DIR) / "export_manifest.json",
    GATE_DIR / "deployment_gate_report.json",
    GATE_DIR / "deployment_gate_report.md",
):
    shutil.copy2(src, PACKAGE_DIR / src.name)

archive = shutil.make_archive(
    str(STAGE5 / "hex_package"), "zip", root_dir=STAGE5, base_dir="hex_package"
)
print("Download this from Drive to your Mac:", archive)

rec_gguf_name = Path(export_manifest["quantized_ggufs"][rec_quant]).name
hex_id = export_manifest["expected_hex_model_ids"][rec_quant]
print("\\nOn your Mac (unzip hex_package.zip && cd hex_package, then copy-paste):")
print(f'hex model import "{rec_gguf_name}" --name "my-voice-{rec_quant.lower()}"')
print(f"hex model use {hex_id} --language {LANGUAGE}")
print(f"hex transcribe test_clips/0000_*.wav --model {hex_id} --language {LANGUAGE}   # keep Hex running for warm RTF")
print(
    f"voice-train-verify hex-bench --manifest test.jsonl --model-id {hex_id} "
    f"--stock-model-id cohere_transcribe_2_nano --language {LANGUAGE} --output hex_bench.json"
)
"""


def _code_cell(source: str) -> NotebookNode:
    return nbformat.v4.new_code_cell(source=source, metadata={"cellView": "form"})


def _markdown_cell(source: str) -> NotebookNode:
    return nbformat.v4.new_markdown_cell(source=source)


def build_colab_notebook() -> NotebookNode:
    """Return the complete, validated Colab notebook as an nbformat NotebookNode."""
    cells = [
        _markdown_cell(_HEADER_MARKDOWN),
        _code_cell(_CELL_0),
        _markdown_cell(
            "## Stage 1 - Check your audio, then decide GO / NO-GO\n"
            "First we check every recording for clipping, silence and noise, then we run the "
            "**stock** model on your real microphone audio. If the errors are mostly spelling "
            "variants that Hex word replacements can fix, we tell you to try that first."
        ),
        _code_cell(_CELL_1),
        _markdown_cell(
            "## Stage 2a - Prepare audio and review transcripts\n"
            "Audio is converted to 16 kHz mono, sliced with **Silero VAD** (each clip <= 28 s) "
            "and pre-transcribed. You then fix the spreadsheet."
        ),
        _code_cell(_CELL_2),
        _markdown_cell(
            "## Stage 2b - Ingest review, split by session, guard against leakage\n"
            "The split is atomic per recording session; shared sessions, files, duplicate "
            "transcripts or overlapping phrases raise `SplitLeakageError` and stop the run. "
            "A general-speech replay set keeps the model from forgetting normal English."
        ),
        _code_cell(_CELL_3),
        _markdown_cell(
            "## Pre-training smoke gate\n"
            "Before using A100 time we prove the whole export path works: tools execute, the "
            "`transformers==5.27.0` shim matches the published CTC vocabulary, and an optional "
            "checkpoint round-trips through convert + quantize."
        ),
        _code_cell(_CELL_4),
        _markdown_cell(
            "## Stage 3 - Fine-tune on the A100\n"
            "LoRA keeps the base model intact, the encoder's lower layers stay frozen, and 15% "
            "general-speech replay prevents forgetting. Checkpoints go directly to Drive."
        ),
        _code_cell(_CELL_5),
        _markdown_cell(
            "## Stage 4 - Export and package for Hex\n"
            "The adapter is merged, cast to BF16, saved as one normalized safetensors file, "
            "converted to GGUF and quantized to **F16**, **Q8_0** and **Q5_K_M**."
        ),
        _code_cell(_CELL_6),
        _markdown_cell(
            "## Stage 5 - Blocking deployment gate\n"
            "We compare stock vs fine-tuned vs every quantized GGUF on unseen sessions and "
            "general speech. The run is blocked unless personal WER/CER improve, general speech "
            "does not regress, and quantization drift stays below 0.5 WER points."
        ),
        _code_cell(_CELL_7),
    ]
    for index, cell in enumerate(cells):
        # Deterministic ids keep the committed .ipynb byte-for-byte reproducible.
        cell["id"] = f"cell-{index:02d}"

    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.update(
        {
            "colab": {"provenance": [], "gpuType": "A100", "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        }
    )
    nbformat.validate(notebook)
    return notebook


def write_colab_notebook(output_path: Path = DEFAULT_NOTEBOOK_PATH) -> Path:
    """Write the generated notebook to ``output_path`` (creating parent directories)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_colab_notebook()
    with output_path.open("w", encoding="utf-8") as handle:
        nbformat.write(notebook, handle)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voice_train.build_notebook")
    parser.add_argument("--output", type=Path, default=DEFAULT_NOTEBOOK_PATH)
    args = parser.parse_args(argv)
    written = write_colab_notebook(args.output)
    print(f"Wrote {written}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
