"""Shared pytest fixtures providing deterministic synthetic 16 kHz WAV audio & multi-session manifests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voice_train.contracts import SAMPLE_RATE, UtteranceRecord


def generate_speech_like_wav(
    path: Path,
    segments: list[tuple[float, float]] | None = None,
    total_duration_s: float = 6.0,
    sample_rate: int = SAMPLE_RATE,
    channels: int = 1,
    amplitude: float = 0.25,
    noise_std: float = 0.002,
    dc_offset: float = 0.0,
    seed: int = 0,
) -> Path:
    """Create a deterministic synthetic WAV with speech-like formant bursts and silence gaps."""
    rng = np.random.default_rng(seed)
    n_samples = int(round(total_duration_s * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    signal = rng.normal(0.0, noise_std, size=n_samples)

    if segments is None:
        segments = [(0.5, 2.5), (3.2, 5.4)]

    for idx, (start_s, end_s) in enumerate(segments):
        s_i = max(0, int(round(start_s * sample_rate)))
        e_i = min(n_samples, int(round(end_s * sample_rate)))
        if e_i <= s_i:
            continue
        seg_t = t[s_i:e_i]
        # Speech-band harmonic bundle (180 Hz fundamental + formants at 540, 1260, 2340 Hz)
        f0 = 170.0 + 15.0 * (idx % 3)
        burst = (
            0.50 * np.sin(2 * np.pi * f0 * seg_t)
            + 0.30 * np.sin(2 * np.pi * (3.1 * f0) * seg_t)
            + 0.15 * np.sin(2 * np.pi * (7.0 * f0) * seg_t)
            + 0.05 * np.sin(2 * np.pi * (13.0 * f0) * seg_t)
        )
        # Smooth 20ms cosine fade-in/out to avoid click artifacts
        fade = min(int(0.02 * sample_rate), (e_i - s_i) // 4)
        if fade > 1:
            ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, fade)))
            burst[:fade] *= ramp
            burst[-fade:] *= ramp[::-1]
        signal[s_i:e_i] += amplitude * burst

    signal = np.clip(signal + dc_offset, -1.0, 1.0).astype(np.float32)
    if channels > 1:
        signal = np.stack([signal for _ in range(channels)], axis=-1)

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), signal, sample_rate, subtype="PCM_16")
    return path


@pytest.fixture
def synthetic_wav_factory(tmp_path: Path):
    """Factory fixture for creating synthetic WAV files in tmp_path."""

    def _make(name: str = "sample.wav", **kwargs) -> Path:
        return generate_speech_like_wav(tmp_path / name, **kwargs)

    return _make


@pytest.fixture
def synthetic_clean_wav(tmp_path: Path) -> Path:
    return generate_speech_like_wav(
        tmp_path / "clean_16k.wav",
        segments=[(0.4, 2.2), (2.9, 5.1)],
        total_duration_s=5.6,
        sample_rate=SAMPLE_RATE,
        amplitude=0.25,
        noise_std=0.001,
        seed=1,
    )


@pytest.fixture
def synthetic_clipped_wav(tmp_path: Path) -> Path:
    return generate_speech_like_wav(
        tmp_path / "clipped_16k.wav",
        segments=[(0.2, 3.8)],
        total_duration_s=4.0,
        sample_rate=SAMPLE_RATE,
        amplitude=2.5,  # intentionally saturates > 1.0
        noise_std=0.001,
        seed=2,
    )


@pytest.fixture
def synthetic_silent_wav(tmp_path: Path) -> Path:
    return generate_speech_like_wav(
        tmp_path / "silent_16k.wav",
        segments=[],
        total_duration_s=3.0,
        sample_rate=SAMPLE_RATE,
        amplitude=0.0,
        noise_std=1e-5,
        seed=3,
    )


@pytest.fixture
def synthetic_stereo_48k_wav(tmp_path: Path) -> Path:
    return generate_speech_like_wav(
        tmp_path / "stereo_48k.wav",
        segments=[(0.3, 2.5)],
        total_duration_s=3.0,
        sample_rate=48000,
        channels=2,
        amplitude=0.25,
        noise_std=0.001,
        seed=4,
    )


@pytest.fixture
def multi_session_utterances(tmp_path: Path) -> list[UtteranceRecord]:
    """Six distinct recording sessions with non-overlapping synthetic audio and transcripts."""
    session_texts = {
        "sess_2026_01": [
            "Open the terminal and inspect the deployment pipeline logs.",
            "Check whether the audio buffer shows unexpected latency spikes.",
            "Schedule the afternoon architecture sync with the compiler team.",
        ],
        "sess_2026_02": [
            "Quantization drift must stay below half a percentage point.",
            "Record three separate dictation sessions across different rooms.",
            "Verify microphone gain before capturing technical terminology.",
        ],
        "sess_2026_03": [
            "Compile the local transcription engine with tools enabled.",
            "Confirm that every tensor uses bfloat sixteen precision cleanly.",
            "Compare baseline accuracy against fine tuned predictions carefully.",
        ],
        "sess_2026_04": [
            "Review pull requests for memory safety and deterministic tests.",
            "Export the merged adapter checkpoint into a single safetensors file.",
            "Measure real time factor while the desktop daemon remains warm.",
        ],
        "sess_2026_05": [
            "Natural room acoustics help the encoder generalize to live dictation.",
            "Preserve punctuation and casing across long technical sentences.",
        ],
        "sess_2026_06": [
            "Hold out completely unseen sessions for final verification gating.",
            "Avoid leaking repeated prompts between training and evaluation.",
        ],
    }

    records: list[UtteranceRecord] = []
    idx = 0
    for session_id, texts in session_texts.items():
        source_file = tmp_path / "raw" / f"{session_id}.wav"
        for local_i, text in enumerate(texts):
            idx += 1
            wav_path = tmp_path / "clips" / f"{session_id}_u{local_i:02d}.wav"
            dur = 2.5 + 0.4 * (idx % 4)
            generate_speech_like_wav(
                wav_path,
                segments=[(0.2, dur - 0.2)],
                total_duration_s=dur,
                seed=100 + idx,
            )
            records.append(
                UtteranceRecord(
                    utterance_id=f"{session_id}_u{local_i:02d}",
                    session_id=session_id,
                    source_audio=str(source_file),
                    wav_path=str(wav_path),
                    start_s=local_i * 4.0,
                    end_s=local_i * 4.0 + dur,
                    duration_s=dur,
                    raw_pre_transcript=text,
                    reference_text=text,
                )
            )
    return records
