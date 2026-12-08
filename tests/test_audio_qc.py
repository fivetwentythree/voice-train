"""Tests for audio QC: synthetic clean/clipped/silent/stereo fixtures and aggregation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from voice_train.audio_qc import inspect_audio_file, main, run_preflight_qc


def test_clean_16k_wav_passes(synthetic_clean_wav: Path) -> None:
    report = inspect_audio_file(synthetic_clean_wav)
    assert report.passed, report.errors
    assert not report.errors
    assert report.sample_rate == 16000
    assert report.channels == 1
    assert report.duration_s > 5.0
    assert report.snr_estimate_db > 10.0
    assert report.silence_ratio < 0.85
    assert report.clipped_fraction == 0.0


def test_clipped_wav_fails(synthetic_clipped_wav: Path) -> None:
    report = inspect_audio_file(synthetic_clipped_wav)
    assert not report.passed
    assert report.clipped_fraction > 0.005
    assert any("clipping" in err.lower() for err in report.errors)


def test_silent_wav_fails(synthetic_silent_wav: Path) -> None:
    report = inspect_audio_file(synthetic_silent_wav)
    assert not report.passed
    assert report.silence_ratio > 0.85
    assert any("silence" in err.lower() for err in report.errors)


def test_stereo_48k_warns_but_passes(synthetic_stereo_48k_wav: Path) -> None:
    report = inspect_audio_file(synthetic_stereo_48k_wav)
    assert report.passed, report.errors
    assert report.sample_rate == 48000
    assert report.channels == 2
    joined = " ".join(report.warnings).lower()
    assert "sample rate" in joined
    assert "channels" in joined


def test_short_wav_fails(synthetic_wav_factory) -> None:
    path = synthetic_wav_factory("short.wav", segments=[(0.1, 0.4)], total_duration_s=0.5)
    report = inspect_audio_file(path, min_duration_s=1.0)
    assert not report.passed
    assert any("short" in err.lower() for err in report.errors)


def test_unreadable_file_fails_gracefully(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.wav"
    bad.write_text("this is not audio")
    report = inspect_audio_file(bad)
    assert not report.passed
    assert report.errors
    assert report.duration_s == 0.0


def test_dc_offset_is_removed_as_error(synthetic_wav_factory) -> None:
    path = synthetic_wav_factory("dc.wav", dc_offset=0.4, total_duration_s=3.0)
    report = inspect_audio_file(path, max_dc_offset=0.05)
    assert not report.passed
    assert any("dc offset" in err.lower() for err in report.errors)


def test_run_preflight_qc_aggregates_and_writes_json(
    tmp_path: Path,
    synthetic_clean_wav: Path,
    synthetic_clipped_wav: Path,
    synthetic_silent_wav: Path,
) -> None:
    raw = tmp_path / "raw" / "session_01"
    raw.mkdir(parents=True)
    shutil.copy(synthetic_clean_wav, raw / "clean.wav")
    shutil.copy(synthetic_clipped_wav, raw / "clipped.wav")
    shutil.copy(synthetic_silent_wav, raw / "silent.wav")

    out_json = tmp_path / "qc.json"
    summary = run_preflight_qc(tmp_path / "raw", output_json=out_json)

    assert summary["num_files"] == 3
    assert summary["pass_count"] == 1
    assert summary["fail_count"] == 2
    assert summary["total_duration_s"] > 0.0
    assert summary["inferred_session_count"] == 1
    payload = json.loads(out_json.read_text())
    assert payload["num_files"] == 3
    assert len(payload["reports"]) == 3


def test_cli_exit_codes(tmp_path: Path, synthetic_clean_wav: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["--input-dir", str(empty)]) == 2

    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    shutil.copy(synthetic_clean_wav, ok_dir / "clean.wav")
    assert main(["--input-dir", str(ok_dir), "--output", str(tmp_path / "out.json")]) == 0
    assert (tmp_path / "out.json").exists()


def test_nan_and_inf_audio_fail_qc(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    bad = tmp_path / "nan_audio.wav"
    samples = np.zeros(32000, dtype=np.float32)
    samples[::2] = np.nan
    sf.write(str(bad), samples, 16000, subtype="FLOAT")

    report = inspect_audio_file(bad)
    assert not report.passed
    assert any("non-finite" in err.lower() for err in report.errors)
