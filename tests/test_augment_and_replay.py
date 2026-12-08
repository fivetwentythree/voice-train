"""Tests for SpecAugment, waveform perturbation, replay mixing and general eval prep."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from voice_train.augment import SpecAugment, perturb_waveform
from voice_train.contracts import MAX_TRAINING_CLIP_SEC, SAMPLE_RATE, UtteranceRecord
from voice_train.replay import mix_epoch_records, prepare_replay_and_general_eval

# ---------------------------------------------------------------------------
# SpecAugment
# ---------------------------------------------------------------------------


def _features_with_mask() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    features = torch.randn(3, 120, 128)
    mask = torch.ones(3, 120, dtype=torch.long)
    mask[1, 80:] = 0
    mask[2, 100:] = 0
    return features, mask


def test_specaugment_never_corrupts_padded_frames() -> None:
    features, mask = _features_with_mask()
    augment = SpecAugment(
        freq_mask_param=30,
        num_freq_masks=5,
        time_mask_ratio=0.2,
        num_time_masks=5,
        fill_value=123.0,
    ).train()
    out = augment(features, mask)

    for i in range(features.shape[0]):
        padded = mask[i] == 0
        assert torch.equal(out[i][padded], features[i][padded])
    # Both frequency (axis 2) and time (axis 1) masks actually fired.
    assert torch.any(out[0] == 123.0)


def test_specaugment_time_and_freq_axes() -> None:
    torch.manual_seed(7)
    features = torch.randn(2, 100, 128)
    mask = torch.ones(2, 100, dtype=torch.long)
    augment = SpecAugment(
        freq_mask_param=40, num_freq_masks=8, time_mask_ratio=0.3, num_time_masks=8, fill_value=0.0
    ).train()
    out = augment(features, mask)

    changed = out != features
    # A frequency mask blanks full columns (all time frames) at some frequency.
    changed_freq = changed.all(dim=1)  # (B, 128)
    assert changed_freq.any()
    # A time mask blanks full rows (all frequencies) at some time frame.
    changed_time = changed.all(dim=2)  # (B, T)
    assert changed_time.any()


def test_specaugment_eval_is_bit_identical() -> None:
    features, mask = _features_with_mask()
    augment = SpecAugment(freq_mask_param=30, num_freq_masks=4, num_time_masks=4).eval()
    out = augment(features, mask)
    assert torch.equal(out, features)
    assert out is features


def test_specaugment_short_utterance_does_not_blank() -> None:
    torch.manual_seed(3)
    features = torch.randn(1, 40, 128)
    mask = torch.zeros(1, 40, dtype=torch.long)
    mask[0, :3] = 1  # valid_t == 3 < 4 -> time masking skipped
    augment = SpecAugment(
        freq_mask_param=18, num_freq_masks=2, time_mask_ratio=0.5, num_time_masks=4, fill_value=99.0
    ).train()
    out = augment(features, mask)

    assert not torch.all(out[0, :3] == 99.0)
    assert torch.equal(out[0, 3:], features[0, 3:])


def test_specaugment_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        SpecAugment()(torch.randn(128, 120))


# ---------------------------------------------------------------------------
# Waveform perturbation
# ---------------------------------------------------------------------------


def test_perturb_waveform_deterministic() -> None:
    audio = (np.random.default_rng(0).standard_normal(16000) * 0.1).astype(np.float32)
    a = perturb_waveform(audio, rng=np.random.default_rng(42))
    b = perturb_waveform(audio, rng=np.random.default_rng(42))
    assert np.array_equal(a, b)
    c = perturb_waveform(audio, rng=np.random.default_rng(43))
    assert not np.array_equal(a, c)


def test_perturb_waveform_respects_max_duration() -> None:
    audio = (np.random.default_rng(1).standard_normal(int(MAX_TRAINING_CLIP_SEC * SAMPLE_RATE)) * 0.1).astype(np.float32)
    # Only slowing factors: must fall back to speed >= 1.0 rather than exceed the cap.
    out = perturb_waveform(
        audio,
        speed_factors=(0.9, 0.95),
        max_duration_s=MAX_TRAINING_CLIP_SEC,
        rng=np.random.default_rng(0),
    )
    assert out.size <= int(MAX_TRAINING_CLIP_SEC * SAMPLE_RATE) + 1
    assert out.dtype == np.float32
    assert out.ndim == 1


def test_perturb_waveform_clips_amplitude() -> None:
    audio = np.full(8000, 5.0, dtype=np.float32)
    out = perturb_waveform(audio, rng=np.random.default_rng(0))
    assert np.max(np.abs(out)) <= 0.99 + 1e-6


# ---------------------------------------------------------------------------
# Replay preparation
# ---------------------------------------------------------------------------


def _row(speaker: str, text: str, duration_s: float, uid: str, sample_rate: int = SAMPLE_RATE):
    n = int(duration_s * sample_rate)
    rng = np.random.default_rng(abs(hash(uid)) % (2**32))
    array = (rng.standard_normal(n) * 0.01).astype(np.float32)
    return {
        "audio": {"array": array, "sampling_rate": sample_rate},
        "text": text,
        "speaker_id": speaker,
        "id": uid,
    }


def test_prepare_replay_and_general_eval_disjoint_and_cached(tmp_path: Path) -> None:
    train_rows = [
        _row("spk_a", "hello world", 3.0, "a1"),
        _row("spk_b", "second clip", 5.0, "b1"),
        _row("spk_c", "too long clip", MAX_TRAINING_CLIP_SEC + 1.5, "c1"),  # filtered: > 28s
        _row("spk_d", "   ", 3.0, "d1"),  # filtered: empty transcript
    ]
    eval_rows = [
        _row("spk_a", "different words", 3.0, "a2"),  # excluded: speaker overlap
        _row("spk_e", "hello world", 4.0, "e2"),  # excluded: transcript overlap
        _row("spk_f", "unique evaluation text", 4.0, "f2"),
        _row("spk_g", "another eval utterance", 2.0, "g2"),
    ]

    def loader(dataset_name: str, dataset_config: str, split: str):
        return train_rows if split == "train.100" else eval_rows

    replay, general = prepare_replay_and_general_eval(
        tmp_path / "cache", replay_count=5, eval_count=5, loader=loader
    )

    assert len(replay) == 2
    assert len(general) == 2
    assert {r.session_id for r in replay}.isdisjoint({r.session_id for r in general})
    assert {r.text_hash for r in replay}.isdisjoint({r.text_hash for r in general})
    assert all(r.split == "train" and r.speaker_tag == "replay" for r in replay)
    assert all(r.split == "test" and r.speaker_tag == "replay" for r in general)
    assert all(1.0 <= r.duration_s <= MAX_TRAINING_CLIP_SEC for r in replay + general)
    assert all(Path(r.wav_path).exists() for r in replay + general)
    assert (tmp_path / "cache" / "replay_train.jsonl").exists()
    assert (tmp_path / "cache" / "general_eval.jsonl").exists()

    # Second call must resume from cache without invoking the loader at all.
    def exploding_loader(*args, **kwargs):
        raise AssertionError("loader must not be called when the cache is warm")

    replay2, general2 = prepare_replay_and_general_eval(
        tmp_path / "cache", replay_count=5, eval_count=5, loader=exploding_loader
    )
    assert [r.utterance_id for r in replay2] == [r.utterance_id for r in replay]
    assert [r.utterance_id for r in general2] == [r.utterance_id for r in general]


# ---------------------------------------------------------------------------
# Epoch mixing
# ---------------------------------------------------------------------------


def _record(idx: int, tag: str) -> UtteranceRecord:
    return UtteranceRecord(
        utterance_id=f"{tag}_{idx}",
        session_id=f"session_{tag}_{idx}",
        source_audio="",
        wav_path=f"/tmp/{tag}_{idx}.wav",
        start_s=0.0,
        end_s=2.0,
        duration_s=2.0,
        reference_text=f"{tag} transcript number {idx}",
    )


def test_mix_epoch_records_hits_ratio_and_varies_by_epoch() -> None:
    personal = [_record(i, "personal") for i in range(100)]
    replay = [_record(i, "replay") for i in range(50)]

    mixed = mix_epoch_records(personal, replay, replay_ratio=0.15, seed=42)
    replay_ids = {r.utterance_id for r in replay}
    picked = [r for r in mixed if r.utterance_id in replay_ids]

    expected = round(len(personal) * 0.15 / (1 - 0.15))
    assert len(mixed) == len(personal) + expected
    assert len(picked) == expected


def test_mix_epoch_records_varies_across_epochs() -> None:
    personal = [_record(i, "personal") for i in range(40)]
    replay = [_record(i, "replay") for i in range(40)]
    replay_ids = {r.utterance_id for r in replay}

    picks = []
    for epoch in range(4):
        mixed = mix_epoch_records(personal, replay, replay_ratio=0.25, seed=42 + epoch)
        picks.append({r.utterance_id for r in mixed if r.utterance_id in replay_ids})
    assert len({frozenset(p) for p in picks}) > 1


def test_mix_epoch_records_noop_when_disabled() -> None:
    personal = [_record(i, "personal") for i in range(5)]
    replay = [_record(i, "replay") for i in range(5)]
    assert mix_epoch_records(personal, replay, replay_ratio=0.0) == personal
    assert mix_epoch_records(personal, [], replay_ratio=0.15) == personal


def test_spec_augment_zero_time_mask_ratio_does_not_mask_time() -> None:
    import torch

    from voice_train.augment import SpecAugment

    aug = SpecAugment(freq_mask_param=0, num_freq_masks=0, time_mask_ratio=0.0, num_time_masks=2)
    aug.train()
    x = torch.ones(2, 40, 128)
    y = aug(x, torch.ones(2, 40, dtype=torch.long))
    assert torch.equal(x, y)


def test_replay_extracts_datasets_v4_audio_decoder_and_bytes(tmp_path: Path) -> None:
    import io

    import soundfile as sf
    import torch

    class _FakeSamples:
        def __init__(self, data: torch.Tensor, sr: int) -> None:
            self.data = data
            self.sample_rate = sr

    class _FakeAudioDecoder:
        def __init__(self, data: torch.Tensor, sr: int) -> None:
            self._samples = _FakeSamples(data, sr)

        def get_all_samples(self) -> _FakeSamples:
            return self._samples

    buf = io.BytesIO()
    sf.write(buf, np.zeros(32000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()

    train_rows = [
        {
            "id": "dec1",
            "speaker_id": "spk_dec",
            "text": "decoded via torchcodec api",
            "audio": _FakeAudioDecoder(torch.zeros(2, 32000, dtype=torch.float32), 16000),
        }
    ]
    eval_rows = [
        {
            "id": "bytes1",
            "speaker_id": "spk_bytes",
            "text": "decoded from raw wav bytes",
            "audio": {"bytes": wav_bytes, "path": "bytes1.wav"},
        }
    ]

    def loader(dataset_name: str, dataset_config: str, split: str):
        return train_rows if split == "train.100" else eval_rows

    replay, general = prepare_replay_and_general_eval(
        tmp_path / "cache_v4", replay_count=5, eval_count=5, loader=loader
    )
    assert len(replay) == 1
    assert len(general) == 1
    assert replay[0].reference_text == "decoded via torchcodec api"
    assert general[0].reference_text == "decoded from raw wav bytes"
