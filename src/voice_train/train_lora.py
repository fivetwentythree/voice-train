"""A100 LoRA fine-tuning for ``CohereAsrV2ForConditionalGeneration``.

This module owns the SOTA single-speaker training recipe: selective freezing with
a hard BatchNorm-eval guarantee, clean-merge LoRA targets, length-bucketed batching,
SpecAugment + waveform perturbation, general-speech replay, held-out unseen-session
WER evaluation, resumable checkpoints and early stopping.

Heavy ML packages (``transformers``, ``peft``, ``datasets``, ``accelerate``) are
imported lazily inside the functions that need them so this module (and its unit
tests) import offline with zero downloads.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Sampler

from voice_train.augment import SpecAugment, perturb_waveform
from voice_train.contracts import (
    MAX_TRAINING_CLIP_SEC,
    SAMPLE_RATE,
    TrainingConfig,
    UtteranceRecord,
    normalize_transcript_for_eval,
    read_utterances_jsonl,
    save_json,
)
from voice_train.replay import mix_epoch_records

__all__ = [
    "CohereAsrV2DataCollator",
    "LengthBucketBatchSampler",
    "apply_selective_freezing",
    "build_lora_config",
    "build_lora_target_modules",
    "enforce_frozen_batchnorm_eval",
    "evaluate_val_wer",
    "main",
    "train_lora",
]


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Length-bucketed batch sampler with deterministic per-epoch jitter.

    Sorts indices by utterance duration (plus small jitter), slices into mega
    buckets, chunks into batches, then shuffles batch order.  Every index appears
    exactly once per epoch and within-batch padding is far lower than random
    shuffling.
    """

    def __init__(
        self,
        durations: Sequence[float],
        batch_size: int,
        seed: int = 42,
        *,
        mega_bucket_multiplier: int = 8,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.durations = np.asarray(list(durations), dtype=np.float64)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.mega_bucket_multiplier = max(1, int(mega_bucket_multiplier))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        n = len(self.durations)
        return 0 if n == 0 else math.ceil(n / self.batch_size)

    def __iter__(self):
        n = len(self.durations)
        if n == 0:
            return iter(())
        rng = np.random.default_rng(self.seed + self.epoch)
        jitter_scale = max(1e-3, 0.05 * float(np.median(self.durations) or 1.0))
        noisy = self.durations + rng.uniform(0.0, jitter_scale, size=n)
        order = list(np.argsort(noisy, kind="stable"))

        mega = self.batch_size * self.mega_bucket_multiplier
        batches: list[list[int]] = []
        for start in range(0, n, mega):
            chunk = order[start : start + mega]
            rng.shuffle(chunk)
            for b in range(0, len(chunk), self.batch_size):
                batches.append([int(i) for i in chunk[b : b + self.batch_size]])
        rng.shuffle(batches)
        return iter(batches)


# ---------------------------------------------------------------------------
# Module resolution helpers
# ---------------------------------------------------------------------------


def _resolve(obj: Any, path: str) -> Any:
    for part in path.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def _resolve_optional(obj: Any, path: str) -> Any | None:
    try:
        return _resolve(obj, path)
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


def _freeze(module: Any) -> int:
    count = 0
    if module is None:
        return 0
    for param in module.parameters():
        if param.requires_grad:
            param.requires_grad = False
            count += param.numel()
    return count


# ---------------------------------------------------------------------------
# LoRA targeting & selective freezing
# ---------------------------------------------------------------------------


def build_lora_target_modules(
    config: TrainingConfig,
    num_encoder_layers: int = 24,
    num_decoder_layers: int = 4,
) -> list[str]:
    """Explicit LoRA suffixes targeting only unfrozen modules.

    Guarantees that frozen encoder layers ``0..K-1`` (``K = freeze_encoder_layers``),
    the subsampler, every ``conv`` module, ``alignment_head`` and the tied
    ``embed_tokens``/``proj_out`` never receive adapters.
    """
    modules: list[str] = []
    scope = config.lora_scope

    if scope in ("encoder_and_decoder", "encoder_only"):
        start = max(0, min(int(config.freeze_encoder_layers), num_encoder_layers))
        for layer in range(start, num_encoder_layers):
            base = f"encoder.layers.{layer}"
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                modules.append(f"{base}.self_attn.{proj}")
            for ff in ("feed_forward1", "feed_forward2"):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    modules.append(f"{base}.{ff}.{proj}")

    if scope in ("encoder_and_decoder", "decoder_only"):
        for layer in range(num_decoder_layers):
            base = f"decoder.layers.{layer}"
            for attn in ("self_attn", "encoder_attn"):
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    modules.append(f"{base}.{attn}.{proj}")
            for proj in ("gate_proj", "up_proj", "down_proj"):
                modules.append(f"{base}.mlp.{proj}")

    if config.include_projector_lora:
        modules.append("multi_modal_projector.linear")

    # Preserve order while removing duplicates.
    return list(dict.fromkeys(modules))


def build_lora_config(config: TrainingConfig, **overrides: Any) -> Any:
    """Build a clean-merge ``peft.LoraConfig`` (standard LoRA, no extra keys)."""
    try:
        from peft import LoraConfig
    except ImportError as exc:  # pragma: no cover - colab-only dependency
        raise ImportError(
            "build_lora_config requires 'peft'. Install with `pip install '.[colab]'`."
        ) from exc

    target_modules = overrides.pop("target_modules", None) or build_lora_target_modules(config)
    kwargs: dict[str, Any] = {
        "r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "use_rslora": config.use_rslora,
        "bias": "none",
        "use_dora": False,
        "modules_to_save": None,
        "target_modules": target_modules,
    }
    # `lora_bias` exists only on newer PEFT releases; add it when supported so the
    # merged checkpoint is guaranteed to carry zero extra keys.
    try:
        import dataclasses

        field_names = {f.name for f in dataclasses.fields(LoraConfig)}
        if "lora_bias" in field_names:
            kwargs["lora_bias"] = False
    except (TypeError, ImportError):
        pass
    kwargs.update(overrides)
    return LoraConfig(**kwargs)


def enforce_frozen_batchnorm_eval(model: nn.Module) -> int:
    """Force every frozen ``_BatchNorm`` into ``eval`` mode; return how many.

    ``requires_grad=False`` does not stop ``running_mean``/``running_var`` updates
    during ``model.train()``.  This must run after *every* ``model.train()`` call.
    """
    pinned = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            params = list(module.parameters(recurse=False))
            if not params or all(not p.requires_grad for p in params):
                module.eval()
                pinned += 1
    return pinned


def apply_selective_freezing(model: nn.Module, config: TrainingConfig) -> dict[str, int]:
    """Freeze frontend/lower-encoder/conv/heads and pin frozen BatchNorm to eval."""
    if config.freeze_subsampler:
        _freeze(_resolve_optional(model, "model.encoder.subsampler"))

    layers = _resolve_optional(model, "model.encoder.layers")
    if layers is not None:
        k = max(0, min(int(config.freeze_encoder_layers), len(layers)))
        for layer in layers[:k]:
            _freeze(layer)
        if config.freeze_conv_modules:
            for layer in layers:
                _freeze(_resolve_optional(layer, "conv"))

    if config.freeze_alignment_head:
        _freeze(_resolve_optional(model, "alignment_head"))

    # Tied output embedding / projection stay frozen.
    _freeze(_resolve_optional(model, "model.decoder.embed_tokens"))
    _freeze(_resolve_optional(model, "proj_out"))

    frozen_bn_modules = enforce_frozen_batchnorm_eval(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "frozen_params": int(total_params - trainable_params),
        "frozen_bn_modules": int(frozen_bn_modules),
    }


# ---------------------------------------------------------------------------
# Data loading / collation
# ---------------------------------------------------------------------------


def _record_field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def _load_wav(path: str | Path) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE and audio.size:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(SAMPLE_RATE, sr)
        audio = np.asarray(resample_poly(audio, SAMPLE_RATE // g, sr // g), dtype=np.float32)
    return audio.astype(np.float32)


def build_conversation_messages(
    reference_text: str,
    language: str | None = "en",
    transcript_mode: str = "verbatim",
) -> list[dict[str, Any]]:
    """Mirror ``chat_template.jinja``: user audio+mode turn, assistant string transcript turn."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "audio"},
                {
                    "type": "text",
                    "language": language,
                    "transcript_mode": transcript_mode,
                },
            ],
        },
        {
            "role": "assistant",
            "content": reference_text,
        },
    ]


def _render_cohere_training_prompt(
    processor: Any,
    reference_text: str,
    language: str | None = "en",
    transcript_mode: str = "verbatim",
) -> str:
    """Render full CohereAsrV2 prompt + transcript + EOS using chat_template.jinja."""
    conv = build_conversation_messages(reference_text, language, transcript_mode)
    if hasattr(processor, "apply_chat_template"):
        rendered = processor.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=False,
        )
        if isinstance(rendered, list):
            rendered = rendered[0]
        return str(rendered)
    lang_tok = "unklang" if language is None else str(language)
    return (
        f"<|startofcontext|><|startoftranscript|><|pnc|>"
        f"<|{transcript_mode}|><|{lang_tok}|>{reference_text}<|endoftext|>"
    )


class CohereAsrV2DataCollator:
    """Load WAVs, optionally perturb, run the processor, and SpecAugment features."""

    def __init__(
        self,
        processor: Any,
        spec_augment: nn.Module | None = None,
        language: str = "en",
        transcript_mode: str = "verbatim",
        training: bool = True,
        max_audio_sec: float = MAX_TRAINING_CLIP_SEC,
        *,
        augment_waveform: bool = False,
        speed_factors: tuple[float, ...] = (0.95, 1.0, 1.05),
        gain_jitter_db: float = 3.0,
        seed: int = 42,
    ) -> None:
        self.processor = processor
        self.spec_augment = spec_augment
        self.language = language
        self.transcript_mode = transcript_mode
        self.training = training
        self.max_audio_sec = float(max_audio_sec)
        self.augment_waveform = augment_waveform
        self.speed_factors = tuple(speed_factors)
        self.gain_jitter_db = float(gain_jitter_db)
        self.seed = int(seed)

    def _prepare_audio(self, record: Any, index: int) -> np.ndarray:
        wav_path = _record_field(record, "wav_path") or _record_field(record, "source_audio")
        if not wav_path:
            raise ValueError(f"record {index} has no wav_path/source_audio")
        audio = _load_wav(wav_path)
        duration_s = audio.size / float(SAMPLE_RATE)
        if duration_s > self.max_audio_sec + 1e-6:
            raise ValueError(
                f"clip {wav_path} is {duration_s:.3f}s > max_audio_sec={self.max_audio_sec:.3f}s; "
                "training clips must be strictly <= 28.0s"
            )
        if self.training and self.augment_waveform:
            rng = np.random.default_rng(self.seed + index)
            audio = perturb_waveform(
                audio,
                sample_rate=SAMPLE_RATE,
                speed_factors=self.speed_factors,
                gain_jitter_db=self.gain_jitter_db,
                max_duration_s=self.max_audio_sec,
                rng=rng,
            )
        return audio

    def _call_processor(self, audios: list[np.ndarray], texts: list[str]) -> dict[str, Any]:
        rendered_prompts = [
            _render_cohere_training_prompt(
                self.processor, t, language=self.language, transcript_mode=self.transcript_mode
            )
            for t in texts
        ]
        try:
            batch = dict(
                self.processor(
                    audio=audios,
                    text=rendered_prompts,
                    output_labels=True,
                    return_tensors="pt",
                )
            )
        except TypeError:
            batch = dict(self.processor(audio=audios, text=rendered_prompts, output_labels=True))
        batch.pop("audio_chunk_index", None)
        return batch

    def __call__(self, records: Sequence[Any]) -> dict[str, Any]:
        audios: list[np.ndarray] = []
        texts: list[str] = []
        for index, record in enumerate(records):
            audios.append(self._prepare_audio(record, index))
            text = _record_field(record, "reference_text") or _record_field(record, "text") or ""
            texts.append(text)

        batch = self._call_processor(audios, texts)
        if "decoder_input_ids" not in batch or "labels" not in batch:
            raise ValueError(
                "processor(..., output_labels=True) must return BOTH 'decoder_input_ids' and "
                "'labels'; passing masked labels alone makes the model run shift_tokens_right "
                "and destroys the prompt tokens."
            )

        if self.training and self.spec_augment is not None:
            if isinstance(self.spec_augment, nn.Module):
                self.spec_augment.train(True)
            batch["input_features"] = self.spec_augment(
                batch["input_features"], batch.get("attention_mask")
            )
        return batch


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _inference_inputs(
    processor: Any,
    audios: list[np.ndarray],
    language: str,
    transcript_mode: str,
) -> dict[str, Any]:
    if hasattr(processor, "apply_transcription_request"):
        try:
            out = processor.apply_transcription_request(
                audio=audios,
                language=language,
                transcript_mode=transcript_mode,
                tokenize=True,
                return_tensors="pt",
            )
            return {
                k: v
                for k, v in dict(out).items()
                if k in ("input_features", "attention_mask", "decoder_input_ids")
            }
        except TypeError:
            pass
    out = processor(
        audio=audios,
        language=language,
        transcript_mode=transcript_mode,
        return_tensors="pt",
    )
    return {
        k: v
        for k, v in dict(out).items()
        if k in ("input_features", "attention_mask", "decoder_input_ids")
    }


def _model_float_dtype(model: nn.Module) -> torch.dtype | None:
    model_dtype = getattr(model, "dtype", None)
    if isinstance(model_dtype, torch.dtype) and model_dtype.is_floating_point:
        return model_dtype
    for p in model.parameters():
        if p.is_floating_point():
            return p.dtype
    return None


def _move_batch(
    batch: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for k, v in batch.items():
        if k == "audio_chunk_index":
            continue
        if torch.is_tensor(v):
            if v.is_floating_point() and dtype is not None:
                moved[k] = v.to(device=device, dtype=dtype)
            else:
                moved[k] = v.to(device=device)
        else:
            moved[k] = v
    return moved


def evaluate_val_wer(
    model: nn.Module,
    processor: Any,
    val_records: Sequence[UtteranceRecord],
    *,
    language: str = "en",
    transcript_mode: str = "verbatim",
    batch_size: int = 8,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Greedy-decode the held-out unseen-session split and score WER/CER with jiwer."""
    try:
        import jiwer
    except ImportError as exc:  # pragma: no cover - core dependency
        raise ImportError("evaluate_val_wer requires 'jiwer'.") from exc

    if not val_records:
        raise ValueError("val_records must be non-empty")

    device = torch.device(device)
    model_dtype = _model_float_dtype(model)
    was_training = model.training
    model.eval()
    references: list[str] = []
    hypotheses: list[str] = []

    with torch.inference_mode():
        for start in range(0, len(val_records), batch_size):
            chunk = val_records[start : start + batch_size]
            audios = [_load_wav(r.wav_path) for r in chunk]
            inputs = _inference_inputs(processor, audios, language, transcript_mode)
            inputs = _move_batch(inputs, device, dtype=model_dtype)
            generated = model.generate(**inputs, do_sample=False, num_beams=1)
            if hasattr(processor, "batch_decode"):
                decoded = processor.batch_decode(generated, skip_special_tokens=True)
            else:
                decoded = processor.tokenizer.batch_decode(generated, skip_special_tokens=True)
            references.extend(r.reference_text for r in chunk)
            hypotheses.extend(decoded)

    if was_training:
        model.train()
        enforce_frozen_batchnorm_eval(model)

    norm_refs = [normalize_transcript_for_eval(r) for r in references]
    norm_hyps = [normalize_transcript_for_eval(h) for h in hypotheses]
    pairs = [(r, h) for r, h in zip(norm_refs, norm_hyps) if r]
    if not pairs:
        return {
            "wer": 0.0,
            "cer": 0.0,
            "raw_wer": 0.0,
            "raw_cer": 0.0,
            "num_utterances": len(references),
            "references": references,
            "hypotheses": hypotheses,
        }
    ref_texts = [p[0] for p in pairs]
    hyp_texts = [p[1] for p in pairs]
    raw_pairs = [(r, h) for r, h in zip(references, hypotheses) if r.strip()]
    return {
        "wer": float(jiwer.wer(ref_texts, hyp_texts)),
        "cer": float(jiwer.cer(ref_texts, hyp_texts)),
        "raw_wer": float(jiwer.wer([p[0] for p in raw_pairs], [p[1] for p in raw_pairs]))
        if raw_pairs
        else 0.0,
        "raw_cer": float(jiwer.cer([p[0] for p in raw_pairs], [p[1] for p in raw_pairs]))
        if raw_pairs
        else 0.0,
        "num_utterances": len(references),
        "references": references,
        "hypotheses": hypotheses,
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    kwargs = {"lr": config.learning_rate, "weight_decay": config.weight_decay}
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(params, **kwargs)


def _make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float):
    total = max(1, total_steps)
    warmup = max(1, int(warmup_ratio * total))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _load_records(path: str | Path | None) -> list[UtteranceRecord]:
    if not path:
        return []
    return read_utterances_jsonl(path)


def train_lora(
    train_manifest: str | Path,
    val_manifest: str | Path,
    config: TrainingConfig,
    *,
    replay_manifest: str | Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run the full LoRA fine-tuning loop and return a summary dict."""
    try:
        from peft import get_peft_model
        from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
    except ImportError as exc:  # pragma: no cover - colab-only dependency
        raise ImportError(
            "train_lora requires 'transformers' and 'peft'. Install with "
            "`pip install '.[colab]'`."
        ) from exc

    _set_seed(config.seed)
    if config.tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best_adapter"
    checkpoint_dir = output_dir / "last_checkpoint"

    train_records = _load_records(train_manifest)
    val_records = _load_records(val_manifest)
    replay_records = _load_records(replay_manifest)
    if not train_records:
        raise ValueError("train_manifest is empty")
    if not val_records:
        raise ValueError("val_manifest is empty")

    dtype = torch.bfloat16 if config.bf16 else torch.float32
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        config.base_model_id,
        revision=config.base_model_revision,
        dtype=dtype,
        attn_implementation=config.attn_implementation,
    )
    processor = AutoProcessor.from_pretrained(
        config.base_model_id, revision=config.base_model_revision
    )

    if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    freeze_stats = apply_selective_freezing(model, config)
    lora_config = build_lora_config(config)
    model = get_peft_model(model, lora_config)
    enforce_frozen_batchnorm_eval(model)
    model.to(device)
    model_dtype = _model_float_dtype(model)

    spec_augment = None
    if config.spec_augment_enabled:
        spec_augment = SpecAugment(
            freq_mask_param=config.spec_freq_mask_param,
            num_freq_masks=config.spec_num_freq_masks,
            time_mask_ratio=config.spec_time_mask_ratio,
            num_time_masks=config.spec_num_time_masks,
        )
    train_collator = CohereAsrV2DataCollator(
        processor,
        spec_augment=spec_augment,
        language=config.language,
        transcript_mode=config.transcript_mode,
        training=True,
        max_audio_sec=config.max_audio_sec,
        augment_waveform=config.speed_perturb_enabled,
        speed_factors=config.speed_perturb_factors,
        gain_jitter_db=config.gain_jitter_db,
        seed=config.seed,
    )
    optimizer = _make_optimizer(model, config)

    accum = max(1, int(config.grad_accum_steps))
    mixed_epoch_size = len(
        mix_epoch_records(
            train_records,
            replay_records,
            replay_ratio=config.replay_ratio,
            seed=config.seed,
        )
    )
    microbatches_per_epoch = math.ceil(mixed_epoch_size / max(1, config.batch_size))
    steps_per_epoch = max(1, math.ceil(microbatches_per_epoch / accum))
    total_steps = max(1, steps_per_epoch * config.num_epochs)
    scheduler = _make_scheduler(optimizer, total_steps, config.warmup_ratio)

    history: list[dict[str, Any]] = []
    best_wer = float("inf")
    no_improve = 0
    start_epoch = 0
    epochs_completed = 0
    global_step = 0
    last_eval_step = -1

    state_path = checkpoint_dir / "trainer_state.pt"
    if resume and state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        start_epoch = int(state.get("epoch", 0)) + 1
        epochs_completed = int(state.get("epochs_completed", start_epoch))
        global_step = int(state.get("global_step", 0))
        last_eval_step = int(state.get("last_eval_step", -1))
        best_wer = float(state.get("best_wer", float("inf")))
        no_improve = int(state.get("no_improve", 0))
        history = list(state.get("history", []))
        adapter_dir = checkpoint_dir / "adapter"
        if adapter_dir.exists():
            model.load_adapter(str(adapter_dir), adapter_name="default", is_trainable=True)
            if hasattr(model, "set_adapter"):
                model.set_adapter("default")
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])

    eval_every_steps = max(1, round(steps_per_epoch * max(config.eval_every_epochs, 1e-6)))
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    def _run_validation(epoch_idx: int, avg_train_loss: float) -> None:
        nonlocal best_wer, no_improve, last_eval_step
        metrics = evaluate_val_wer(
            model,
            processor,
            val_records,
            language=config.language,
            transcript_mode=config.transcript_mode,
            batch_size=config.batch_size,
            device=device,
        )
        last_eval_step = global_step
        entry = {
            "epoch": epoch_idx,
            "global_step": global_step,
            "train_loss": avg_train_loss,
            "val_wer": metrics["wer"],
            "val_cer": metrics["cer"],
        }
        history.append(entry)
        if metrics["wer"] < best_wer:
            best_wer = metrics["wer"]
            no_improve = 0
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            save_json(
                {"best_wer": best_wer, "global_step": global_step},
                output_dir / "best_metrics.json",
            )
        else:
            no_improve += 1
        model.train()
        enforce_frozen_batchnorm_eval(model)

    stop_training = False
    last_epoch_ran = start_epoch - 1
    running_loss = 0.0
    micro_since_eval = 0

    for epoch in range(start_epoch, config.num_epochs):
        last_epoch_ran = epoch
        model.train()
        # CRITICAL: model.train() flips frozen BatchNorm back to training mode.
        enforce_frozen_batchnorm_eval(model)

        epoch_records = mix_epoch_records(
            train_records,
            replay_records,
            replay_ratio=config.replay_ratio,
            seed=config.seed + epoch,
        )
        sampler = LengthBucketBatchSampler(
            [float(r.duration_s) for r in epoch_records],
            batch_size=config.batch_size,
            seed=config.seed,
        )
        sampler.set_epoch(epoch)
        epoch_batches = list(sampler)

        for win_start in range(0, len(epoch_batches), accum):
            window = epoch_batches[win_start : win_start + accum]
            window_len = len(window)
            optimizer.zero_grad(set_to_none=True)

            for batch_indices in window:
                records = [epoch_records[i] for i in batch_indices]
                batch = _move_batch(train_collator(records), device, dtype=model_dtype)
                outputs = model(**batch, use_cache=False)
                if config.label_smoothing > 0:
                    logits = outputs.logits
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        batch["labels"].reshape(-1),
                        ignore_index=-100,
                        label_smoothing=config.label_smoothing,
                    )
                else:
                    loss = outputs.loss
                (loss / window_len).backward()
                running_loss += float(loss.detach())
                micro_since_eval += 1

            if config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            enforce_frozen_batchnorm_eval(model)

            if global_step % eval_every_steps == 0:
                _run_validation(epoch, running_loss / max(1, micro_since_eval))
                running_loss = 0.0
                micro_since_eval = 0
                if no_improve >= config.early_stopping_patience:
                    stop_training = True
                    break

        epochs_completed += 1

        # Guarantee a final evaluation at the end of training if steps ran since last eval.
        is_last_epoch = (epoch == config.num_epochs - 1) or stop_training
        if is_last_epoch and global_step > 0 and last_eval_step < global_step:
            _run_validation(epoch, running_loss / max(1, micro_since_eval))
            running_loss = 0.0
            micro_since_eval = 0

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(checkpoint_dir / "adapter")
        processor.save_pretrained(checkpoint_dir / "adapter")
        torch.save(
            {
                "epoch": epoch,
                "epochs_completed": epochs_completed,
                "global_step": global_step,
                "last_eval_step": last_eval_step,
                "best_wer": best_wer,
                "no_improve": no_improve,
                "history": history,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            state_path,
        )
        save_json(history, output_dir / "training_history.json")

        if stop_training or no_improve >= config.early_stopping_patience:
            break

    return {
        "best_wer": best_wer,
        "global_step": global_step,
        "epochs_completed": epochs_completed,
        "last_epoch": last_epoch_ran,
        "history": history,
        "freeze_stats": freeze_stats,
        "output_dir": str(output_dir),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune Cohere Transcribe 2.0 Nano on personal speech."
    )
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--replay-manifest", default=None)
    parser.add_argument("--replay-ratio", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--freeze-encoder-layers", type=int, default=8)
    parser.add_argument("--language", default="en")
    parser.add_argument("--transcript-mode", default="verbatim")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    config = TrainingConfig(
        language=args.language,
        transcript_mode=args.transcript_mode,
        replay_ratio=args.replay_ratio,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        freeze_encoder_layers=args.freeze_encoder_layers,
        num_epochs=args.epochs,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    summary = train_lora(
        args.train_manifest,
        args.val_manifest,
        config,
        replay_manifest=args.replay_manifest,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
