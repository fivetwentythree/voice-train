"""Tests for LoRA targeting, selective freezing, BatchNorm pinning and collation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from voice_train.contracts import MAX_TRAINING_CLIP_SEC, TrainingConfig, UtteranceRecord
from voice_train.train_lora import (
    CohereAsrV2DataCollator,
    LengthBucketBatchSampler,
    apply_selective_freezing,
    build_lora_target_modules,
    enforce_frozen_batchnorm_eval,
)

# ---------------------------------------------------------------------------
# Miniature CohereAsrV2 hierarchy (real nn.BatchNorm1d inside conv.norm)
# ---------------------------------------------------------------------------


class _MiniFF(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim)
        self.up_proj = nn.Linear(dim, dim)
        self.down_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.gate_proj(x) * self.up_proj(x))


class _MiniConv(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(dim, dim, 1)
        self.depthwise_conv = nn.Conv1d(dim, dim, 1, groups=dim)
        self.norm = nn.BatchNorm1d(dim)
        self.pointwise_conv2 = nn.Conv1d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.transpose(1, 2)
        y = self.pointwise_conv1(y)
        y = self.depthwise_conv(y)
        y = self.norm(y)
        y = self.pointwise_conv2(y)
        return y.transpose(1, 2)


class _MiniAttn(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _MiniEncoderLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self_attn = _MiniAttn(dim)
        self.feed_forward1 = _MiniFF(dim)
        self.feed_forward2 = _MiniFF(dim)
        self.conv = _MiniConv(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.self_attn(x)
        x = self.feed_forward1(x)
        x = self.feed_forward2(x)
        return self.conv(x)


class _MiniEncoder(nn.Module):
    def __init__(self, dim: int, num_layers: int) -> None:
        super().__init__()
        self.subsampler = nn.Linear(dim, dim)
        self.layers = nn.ModuleList([_MiniEncoderLayer(dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.subsampler(x)
        for layer in self.layers:
            x = layer(x)
        return x


class _MiniDecoderLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self_attn = _MiniAttn(dim)
        self.encoder_attn = _MiniAttn(dim)
        self.mlp = _MiniFF(dim)


class _MiniDecoder(nn.Module):
    def __init__(self, dim: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, dim)
        self.layers = nn.ModuleList([_MiniDecoderLayer(dim) for _ in range(num_layers)])


class _MiniModel(nn.Module):
    def __init__(self, dim: int, num_encoder_layers: int, num_decoder_layers: int) -> None:
        super().__init__()
        self.encoder = _MiniEncoder(dim, num_encoder_layers)
        self.decoder = _MiniDecoder(dim, num_decoder_layers)


class _MiniCohere(nn.Module):
    def __init__(
        self, dim: int = 8, num_encoder_layers: int = 4, num_decoder_layers: int = 2
    ) -> None:
        super().__init__()
        self.model = _MiniModel(dim, num_encoder_layers, num_decoder_layers)
        self.proj_out = nn.Linear(dim, 32, bias=False)
        self.alignment_head = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.alignment_head(self.model.encoder(x))


# ---------------------------------------------------------------------------
# Length bucketing
# ---------------------------------------------------------------------------


def _padding(durations: np.ndarray, batches: list[list[int]]) -> float:
    total = 0.0
    for batch in batches:
        longest = max(durations[i] for i in batch)
        total += len(batch) * longest - sum(durations[i] for i in batch)
    return total


def test_length_bucket_sampler_full_coverage() -> None:
    durations = np.random.default_rng(0).uniform(1.0, 20.0, size=101)
    sampler = LengthBucketBatchSampler(durations, batch_size=8, seed=0)
    batches = list(sampler)
    flat = [idx for batch in batches for idx in batch]

    assert sorted(flat) == list(range(101))
    assert len(flat) == len(set(flat))
    assert all(len(batch) <= 8 for batch in batches)
    assert len(sampler) == len(batches)

    sampler.set_epoch(1)
    flat_epoch1 = [idx for batch in sampler for idx in batch]
    assert sorted(flat_epoch1) == list(range(101))


def test_length_bucket_sampler_reduces_padding() -> None:
    durations = np.random.default_rng(1).uniform(1.0, 20.0, size=200)
    sampler = LengthBucketBatchSampler(durations, batch_size=8, seed=0)
    bucketed = list(sampler)

    perm = np.random.default_rng(0).permutation(200)
    random_batches = [list(perm[i : i + 8]) for i in range(0, 200, 8)]

    assert _padding(durations, bucketed) < 0.5 * _padding(durations, random_batches)


# ---------------------------------------------------------------------------
# LoRA targeting
# ---------------------------------------------------------------------------


def test_build_lora_target_modules_excludes_frozen_and_heads() -> None:
    config = TrainingConfig(
        freeze_encoder_layers=8, lora_scope="encoder_and_decoder", include_projector_lora=True
    )
    modules = build_lora_target_modules(config, num_encoder_layers=24, num_decoder_layers=4)

    for layer in range(8):
        assert not any(m.startswith(f"encoder.layers.{layer}.") for m in modules)
    assert "encoder.layers.8.self_attn.q_proj" in modules
    assert "encoder.layers.23.feed_forward2.down_proj" in modules
    assert "decoder.layers.3.self_attn.k_proj" in modules
    assert "decoder.layers.3.encoder_attn.v_proj" in modules
    assert "decoder.layers.3.mlp.up_proj" in modules
    assert "multi_modal_projector.linear" in modules

    for forbidden in ("subsampler", "conv", "alignment_head", "embed_tokens", "proj_out"):
        assert all(forbidden not in module for module in modules)


def test_build_lora_target_modules_scope() -> None:
    encoder_only = build_lora_target_modules(
        TrainingConfig(lora_scope="encoder_only", include_projector_lora=False)
    )
    decoder_only = build_lora_target_modules(
        TrainingConfig(lora_scope="decoder_only", include_projector_lora=False)
    )
    assert all(m.startswith("encoder.") for m in encoder_only)
    assert all(m.startswith("decoder.") for m in decoder_only)


# ---------------------------------------------------------------------------
# Selective freezing + BatchNorm pinning
# ---------------------------------------------------------------------------


def test_apply_selective_freezing_and_batchnorm_stats_stay_frozen() -> None:
    dummy = _MiniCohere(dim=8, num_encoder_layers=4, num_decoder_layers=2)
    config = TrainingConfig(
        freeze_encoder_layers=2,
        freeze_subsampler=True,
        freeze_conv_modules=True,
        freeze_alignment_head=True,
    )
    stats = apply_selective_freezing(dummy, config)

    layer0 = dummy.model.encoder.layers[0]
    layer2 = dummy.model.encoder.layers[2]
    assert all(not p.requires_grad for p in layer0.parameters())
    assert any(p.requires_grad for p in layer2.parameters())
    assert all(not p.requires_grad for p in layer0.conv.parameters())
    assert all(not p.requires_grad for p in dummy.alignment_head.parameters())
    assert all(not p.requires_grad for p in dummy.model.decoder.embed_tokens.parameters())
    assert all(not p.requires_grad for p in dummy.proj_out.parameters())
    assert stats["frozen_params"] > 0
    assert stats["frozen_bn_modules"] == 4

    bn = layer0.conv.norm
    running_mean = bn.running_mean.clone()
    running_var = bn.running_var.clone()
    num_batches = bn.num_batches_tracked.clone()

    dummy.train()  # would normally flip BatchNorm back into training mode
    pinned = enforce_frozen_batchnorm_eval(dummy)
    assert pinned == 4
    assert bn.training is False

    for scale in (1.0, 5.0, 20.0):
        dummy(torch.randn(4, 16, 8) * scale)

    assert torch.equal(bn.running_mean, running_mean)
    assert torch.equal(bn.running_var, running_var)
    assert torch.equal(bn.num_batches_tracked, num_batches)

    # Counterfactual: without pinning, train-mode BatchNorm does mutate its stats.
    bn.train()
    dummy(torch.randn(4, 16, 8) * 30.0)
    assert not torch.equal(bn.running_mean, running_mean)


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


class _FakeProcessor:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, audio=None, text=None, output_labels=False, **kwargs):
        self.calls.append(kwargs)
        batch = len(audio)
        out = {
            "input_features": torch.zeros(batch, 64, 128),
            "attention_mask": torch.ones(batch, 64, dtype=torch.long),
        }
        if output_labels:
            ids = torch.arange(batch * 6).reshape(batch, 6)
            out["decoder_input_ids"] = ids[:, :-1]
            out["labels"] = ids[:, 1:]
        return out


class _RecordingAug(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        self.calls += 1
        return x + 1.0


def _record(wav_path: Path, text: str = "hello there") -> UtteranceRecord:
    return UtteranceRecord(
        utterance_id=wav_path.stem,
        session_id="s",
        source_audio=str(wav_path),
        wav_path=str(wav_path),
        start_s=0.0,
        end_s=3.0,
        duration_s=3.0,
        reference_text=text,
    )


def test_collator_emits_decoder_inputs_and_labels_and_specaugments_in_train(
    synthetic_wav_factory,
) -> None:
    wavs = [
        synthetic_wav_factory("a.wav", total_duration_s=3.0),
        synthetic_wav_factory("b.wav", total_duration_s=3.0),
    ]
    processor = _FakeProcessor()
    augment = _RecordingAug()
    collator = CohereAsrV2DataCollator(
        processor, spec_augment=augment, training=True, max_audio_sec=MAX_TRAINING_CLIP_SEC
    )

    batch = collator([_record(w) for w in wavs])
    assert "decoder_input_ids" in batch
    assert "labels" in batch
    assert augment.calls == 1
    assert torch.all(batch["input_features"] == 1.0)

    eval_collator = CohereAsrV2DataCollator(
        processor, spec_augment=augment, training=False, max_audio_sec=MAX_TRAINING_CLIP_SEC
    )
    eval_batch = eval_collator([_record(w) for w in wavs])
    assert augment.calls == 1  # not called in eval mode
    assert torch.all(eval_batch["input_features"] == 0.0)


def test_collator_rejects_too_long_clip(synthetic_wav_factory) -> None:
    long_wav = synthetic_wav_factory("long.wav", total_duration_s=MAX_TRAINING_CLIP_SEC + 1.0)
    collator = CohereAsrV2DataCollator(_FakeProcessor(), training=True)
    with pytest.raises(ValueError, match="max_audio_sec"):
        collator([_record(long_wav)])


def test_collator_requires_both_labels_and_decoder_inputs(synthetic_wav_factory) -> None:
    class _BadProcessor:
        def __call__(self, audio=None, text=None, output_labels=False, **kwargs):
            return {"input_features": torch.zeros(len(audio), 8, 128)}

    wav = synthetic_wav_factory("c.wav", total_duration_s=2.0)
    collator = CohereAsrV2DataCollator(_BadProcessor(), training=False)
    with pytest.raises(ValueError, match="decoder_input_ids"):
        collator([_record(wav)])


# ---------------------------------------------------------------------------
# Regression tests for Phase 1 supervisor audit findings
# ---------------------------------------------------------------------------


def test_collator_renders_chat_template_with_control_tokens_and_string_assistant(
    synthetic_wav_factory,
) -> None:
    from voice_train.train_lora import build_conversation_messages

    conv = build_conversation_messages("hello world", language="de", transcript_mode="clean")
    assert conv[1]["role"] == "assistant"
    assert isinstance(conv[1]["content"], str)
    assert conv[1]["content"] == "hello world"

    captured_texts: list[str] = []

    class _TemplateProcessor:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            assert not tokenize and not add_generation_prompt
            user_meta = next(c for c in messages[0]["content"] if c["type"] == "text")
            assert isinstance(messages[1]["content"], str)
            return (
                f"<|startofcontext|><|startoftranscript|><|pnc|>"
                f"<|{user_meta['transcript_mode']}|><|{user_meta['language']}|>"
                f"{messages[1]['content']}<|endoftext|>"
            )

        def __call__(self, audio=None, text=None, output_labels=False, **kwargs):
            captured_texts.extend(text)
            batch = len(audio)
            ids = torch.arange(batch * 6).reshape(batch, 6)
            return {
                "input_features": torch.zeros(batch, 32, 128),
                "attention_mask": torch.ones(batch, 32, dtype=torch.long),
                "decoder_input_ids": ids[:, :-1],
                "labels": ids[:, 1:],
                "audio_chunk_index": [(i, None) for i in range(batch)],
            }

    wav = synthetic_wav_factory("tpl.wav", total_duration_s=2.0)
    collator = CohereAsrV2DataCollator(
        _TemplateProcessor(), language="de", transcript_mode="clean", training=False
    )
    batch = collator([_record(wav, text="Guten Tag.")])
    assert captured_texts == [
        "<|startofcontext|><|startoftranscript|><|pnc|><|clean|><|de|>Guten Tag.<|endoftext|>"
    ]
    assert "audio_chunk_index" not in batch


def test_move_batch_and_eval_cast_float_features_to_bf16_and_preserve_bn_eval(
    synthetic_wav_factory,
) -> None:
    from voice_train.train_lora import _move_batch, evaluate_val_wer

    batch = {
        "input_features": torch.ones(2, 16, 128, dtype=torch.float32),
        "attention_mask": torch.ones(2, 16, dtype=torch.long),
        "decoder_input_ids": torch.ones(2, 5, dtype=torch.long),
        "labels": torch.ones(2, 5, dtype=torch.long),
    }
    moved = _move_batch(batch, torch.device("cpu"), dtype=torch.bfloat16)
    assert moved["input_features"].dtype == torch.bfloat16
    assert moved["attention_mask"].dtype == torch.long
    assert moved["decoder_input_ids"].dtype == torch.long

    class _BF16Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(128, 4, 1).to(torch.bfloat16)
            self.bn = nn.BatchNorm1d(4)
            for p in self.bn.parameters():
                p.requires_grad = False
            self.bn.eval()

        @property
        def dtype(self) -> torch.dtype:
            return torch.bfloat16

        def generate(self, input_features, attention_mask=None, decoder_input_ids=None, **kwargs):
            # Real BF16 conv would raise on FP32 inputs
            _ = self.conv(input_features.transpose(1, 2))
            return torch.zeros(input_features.size(0), 2, dtype=torch.long)

    class _EvalProc:
        def apply_transcription_request(self, audio, language, transcript_mode, **kwargs):
            return {
                "input_features": torch.ones(len(audio), 12, 128, dtype=torch.float32),
                "attention_mask": torch.ones(len(audio), 12, dtype=torch.long),
                "decoder_input_ids": torch.ones(len(audio), 4, dtype=torch.long),
                "audio_chunk_index": [(i, None) for i in range(len(audio))],
            }

        def batch_decode(self, generated, skip_special_tokens=True):
            return ["hello there" for _ in range(generated.size(0))]

    model = _BF16Model()
    model.train()
    enforce_frozen_batchnorm_eval(model)
    assert model.bn.training is False

    wav = synthetic_wav_factory("bf16.wav", total_duration_s=2.0)
    res = evaluate_val_wer(model, _EvalProc(), [_record(wav)], device="cpu")
    assert res["wer"] == 0.0
    assert model.training is True
    assert model.bn.training is False  # frozen BN restored to eval!


def test_train_lora_tail_window_scaling_clipping_and_empty_val_rejected(
    tmp_path: Path, synthetic_wav_factory, monkeypatch
) -> None:
    import sys
    import types

    from voice_train.contracts import write_utterances_jsonl
    from voice_train.train_lora import train_lora

    wav1 = synthetic_wav_factory("t1.wav", total_duration_s=2.0)
    wav2 = synthetic_wav_factory("t2.wav", total_duration_s=2.0)
    wav3 = synthetic_wav_factory("t3.wav", total_duration_s=2.0)
    train_manifest = tmp_path / "train.jsonl"
    val_manifest = tmp_path / "val.jsonl"
    empty_val = tmp_path / "empty_val.jsonl"
    write_utterances_jsonl([_record(wav1), _record(wav2), _record(wav3)], train_manifest)
    write_utterances_jsonl([_record(wav1)], val_manifest)
    empty_val.write_text("", encoding="utf-8")

    # Stub peft and transformers in sys.modules for an offline end-to-end loop test
    seen_use_cache: list[bool] = []
    grad_norms_before_step: list[float] = []
    load_adapter_calls: list[dict] = []

    class _FakeOut:
        def __init__(self, loss: torch.Tensor) -> None:
            self.loss = loss
            self.logits = torch.zeros(1, 5, 10)

    class _StubModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

        @property
        def dtype(self) -> torch.dtype:
            return self.w.dtype

        def forward(self, input_features=None, use_cache=True, **kwargs):
            seen_use_cache.append(bool(use_cache))
            return _FakeOut(self.w.sum() * 1.0)

        def generate(self, input_features, **kwargs):
            return torch.zeros(input_features.size(0), 2, dtype=torch.long)

        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapter_config.json").write_text("{}")

        def load_adapter(self, path, adapter_name=None, is_trainable=False):
            assert adapter_name == "default"
            load_adapter_calls.append({"path": path, "adapter_name": adapter_name})

        def set_adapter(self, name):
            assert name == "default"

    class _StubProc:
        def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=False):
            return f"<|en|>{conv[1]['content']}<|endoftext|>"

        def __call__(self, audio=None, text=None, output_labels=False, **kwargs):
            b = len(audio)
            ids = torch.ones(b, 6, dtype=torch.long)
            return {
                "input_features": torch.ones(b, 8, 128),
                "attention_mask": torch.ones(b, 8, dtype=torch.long),
                "decoder_input_ids": ids[:, :-1],
                "labels": ids[:, 1:],
            }

        def apply_transcription_request(self, audio, language, transcript_mode, **kwargs):
            b = len(audio)
            return {
                "input_features": torch.ones(b, 8, 128),
                "attention_mask": torch.ones(b, 8, dtype=torch.long),
                "decoder_input_ids": torch.ones(b, 4, dtype=torch.long),
            }

        def batch_decode(self, generated, skip_special_tokens=True):
            return ["hello there" for _ in range(generated.size(0))]

        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = lambda **kw: kw
    fake_peft.get_peft_model = lambda m, cfg: m
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoProcessor = types.SimpleNamespace(from_pretrained=lambda *a, **k: _StubProc())
    fake_tf.CohereAsrV2ForConditionalGeneration = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: _StubModel()
    )
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    # Empty val manifest rejected before model load
    cfg_empty = TrainingConfig(bf16=False, output_dir=str(tmp_path / "run_empty"))
    with pytest.raises(ValueError, match="val_manifest is empty"):
        train_lora(train_manifest, empty_val, cfg_empty)

    # Hook clip_grad_norm_ to observe exact pre-clip grad magnitude on both full & tail windows
    orig_clip = torch.nn.utils.clip_grad_norm_

    def _spy_clip(params, max_norm):
        plist = list(params)
        grad_norms_before_step.append(float(plist[0].grad.abs().item()))
        return orig_clip(plist, max_norm)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _spy_clip)

    # 3 utterances, batch_size=1, grad_accum=2 -> full window (2) + tail window (1) = 2 steps/epoch!
    cfg = TrainingConfig(
        bf16=False,
        batch_size=1,
        grad_accum_steps=2,
        num_epochs=1,
        max_grad_norm=0.1,
        eval_every_epochs=1.0,
        spec_augment_enabled=False,
        speed_perturb_enabled=False,
        output_dir=str(tmp_path / "run_tail"),
    )
    summary = train_lora(train_manifest, val_manifest, cfg)
    assert summary["global_step"] == 2
    assert summary["epochs_completed"] == 1
    assert summary["best_wer"] == 0.0
    assert (tmp_path / "run_tail" / "best_adapter").exists()
    assert all(flag is False for flag in seen_use_cache)
    # Both full window and tail window have normalized grad 1.0 before clipping to 0.1!
    assert len(grad_norms_before_step) == 2
    assert all(abs(g - 1.0) < 1e-5 for g in grad_norms_before_step)

    # Resume for epoch 2 verifies load_adapter passes adapter_name="default"
    cfg_resume = TrainingConfig(
        bf16=False,
        batch_size=1,
        grad_accum_steps=2,
        num_epochs=2,
        max_grad_norm=0.1,
        eval_every_epochs=1.0,
        spec_augment_enabled=False,
        speed_perturb_enabled=False,
        output_dir=str(tmp_path / "run_tail"),
    )
    summary2 = train_lora(train_manifest, val_manifest, cfg_resume, resume=True)
    assert summary2["epochs_completed"] == 2
    assert len(load_adapter_calls) == 1
    assert load_adapter_calls[0]["adapter_name"] == "default"
