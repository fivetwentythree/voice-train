"""Audio quality control for raw dictation recordings.

`inspect_audio_file` reads any supported audio file, measures the objective
signal properties that matter for ASR fine-tuning, and turns them into
plain-English warnings (things normalization can fix) and blocking errors
(things that would poison a training set). `run_preflight_qc` walks a raw
recording tree and aggregates the reports into a JSON summary.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_train.contracts import SAMPLE_RATE, AudioQCReport, save_json

AUDIO_EXTENSIONS: tuple[str, ...] = (
    ".wav",
    ".m4a",
    ".mp3",
    ".flac",
    ".ogg",
    ".caf",
    ".aiff",
    ".aif",
    ".mp4",
    ".webm",
)

# A frame is "silent" when its RMS is below this level.
SILENCE_FRAME_DBFS = -45.0
FRAME_MS = 20.0
_DB_EPS = 1e-10


# ---------------------------------------------------------------------------
# Low-level audio reading & measurements
# ---------------------------------------------------------------------------


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _read_via_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """Decode an arbitrary container to PCM WAV with ffmpeg, then read it."""
    if not _ffmpeg_available():
        raise RuntimeError("ffmpeg is not available")
    with tempfile.TemporaryDirectory() as tmp:
        decoded = Path(tmp) / "decoded.wav"
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                str(decoded),
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        if proc.returncode != 0 or not decoded.exists():
            raise RuntimeError(f"ffmpeg could not decode {path}: {proc.stderr.strip()}")
        data, sr = sf.read(str(decoded), dtype="float32", always_2d=True)
    return data, int(sr)


def _read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Return ``(samples[n, channels], sample_rate)`` or raise if unreadable."""
    path = Path(path)
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return data, int(sr)
    except Exception as sf_error:
        if _ffmpeg_available():
            return _read_via_ffmpeg(path)
        raise RuntimeError(f"Could not read audio file {path}: {sf_error}") from sf_error


def _frame_matrix(x: np.ndarray, frame_len: int) -> np.ndarray:
    """Split a 1-D signal into non-overlapping frames (drops the remainder)."""
    if x.size == 0:
        return np.zeros((0, frame_len), dtype=np.float64)
    n_frames = x.size // frame_len
    if n_frames == 0:
        return x.reshape(1, -1).astype(np.float64)
    return x[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)


def _frame_db(x: np.ndarray, frame_len: int) -> np.ndarray:
    frames = _frame_matrix(x, frame_len)
    if frames.size == 0:
        return np.zeros(0, dtype=np.float64)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return 20.0 * np.log10(np.maximum(rms, _DB_EPS))


def _rms_dbfs(x: np.ndarray) -> float:
    if x.size == 0:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return float(20.0 * np.log10(max(rms, _DB_EPS)))


def _peak_dbfs(x: np.ndarray) -> float:
    if x.size == 0:
        return float("-inf")
    peak = float(np.max(np.abs(x)))
    return float(20.0 * np.log10(max(peak, _DB_EPS)))


def _estimate_snr_db(x: np.ndarray, frame_len: int) -> float:
    """Robust speech-vs-noise estimate from frame-energy percentiles.

    The 90th percentile approximates active speech frames and the 10th
    percentile approximates the noise floor. Bounded to ``[0, 100]`` so pure
    silence (both percentiles at the numeric floor) reports 0 dB instead of a
    spurious value.
    """
    db = _frame_db(x, frame_len)
    if db.size == 0:
        return 0.0
    speech = float(np.percentile(db, 90))
    noise = float(np.percentile(db, 10))
    snr = speech - noise
    if not np.isfinite(snr):
        return 0.0
    return float(min(100.0, max(0.0, snr)))


def _silence_ratio(x: np.ndarray, frame_len: int) -> float:
    db = _frame_db(x, frame_len)
    if db.size == 0:
        return 1.0
    return float(np.mean(db < SILENCE_FRAME_DBFS))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def inspect_audio_file(
    path: str | Path,
    *,
    min_duration_s: float = 1.0,
    max_clip_fraction: float = 0.005,
    min_snr_db: float = 10.0,
    max_silence_ratio: float = 0.85,
    max_dc_offset: float = 0.05,
    min_rms_dbfs: float = -42.0,
    max_rms_dbfs: float = -6.0,
) -> AudioQCReport:
    """Inspect one audio file and classify it as pass (with warnings) or fail."""
    path = Path(path)
    warnings: list[str] = []
    errors: list[str] = []

    try:
        data, sr = _read_audio(path)
    except Exception as exc:  # noqa: BLE001 - corrupt files must fail gracefully
        return AudioQCReport(
            path=str(path),
            duration_s=0.0,
            sample_rate=0,
            channels=0,
            rms_dbfs=float("-inf"),
            peak_dbfs=float("-inf"),
            clipped_fraction=0.0,
            snr_estimate_db=0.0,
            silence_ratio=1.0,
            dc_offset=0.0,
            passed=False,
            warnings=[],
            errors=[f"Unreadable or corrupt audio file: {exc}"],
        )

    if data.size == 0 or sr <= 0:
        return AudioQCReport(
            path=str(path),
            duration_s=0.0,
            sample_rate=int(sr) if sr > 0 else 0,
            channels=0,
            rms_dbfs=float("-inf"),
            peak_dbfs=float("-inf"),
            clipped_fraction=0.0,
            snr_estimate_db=0.0,
            silence_ratio=1.0,
            dc_offset=0.0,
            passed=False,
            warnings=[],
            errors=["Audio file contains no samples."],
        )

    if not np.all(np.isfinite(data)):
        n_samples, channels = data.shape
        return AudioQCReport(
            path=str(path),
            duration_s=float(n_samples / sr),
            sample_rate=int(sr),
            channels=int(channels),
            rms_dbfs=float("-inf"),
            peak_dbfs=float("-inf"),
            clipped_fraction=0.0,
            snr_estimate_db=0.0,
            silence_ratio=1.0,
            dc_offset=0.0,
            passed=False,
            warnings=[],
            errors=["Audio file contains non-finite (NaN or Inf) samples."],
        )

    n_samples, channels = data.shape
    duration_s = float(n_samples / sr)
    mono = data.mean(axis=1).astype(np.float64)
    flat = data.reshape(-1).astype(np.float64)
    frame_len = max(1, round(sr * FRAME_MS / 1000.0))

    rms = _rms_dbfs(flat)
    peak = _peak_dbfs(flat)
    clipped_fraction = float(np.mean(np.abs(flat) >= 0.999))
    dc_offset = float(np.max(np.abs(data.mean(axis=0)))) if channels else 0.0
    silence_ratio = _silence_ratio(mono, frame_len)
    snr = _estimate_snr_db(mono, frame_len)

    # --- Blocking errors -------------------------------------------------
    if duration_s < min_duration_s:
        errors.append(
            f"Too short ({duration_s:.2f}s < {min_duration_s:.2f}s minimum); "
            "clips this short cannot be trained on."
        )
    if clipped_fraction > max_clip_fraction:
        errors.append(
            f"Severe clipping: {clipped_fraction:.3%} of samples are saturated "
            f"(limit {max_clip_fraction:.3%}). Lower the input gain and re-record."
        )
    if silence_ratio > max_silence_ratio:
        errors.append(
            f"Near-total silence: {silence_ratio:.1%} of frames are below "
            f"{SILENCE_FRAME_DBFS:.0f} dBFS (limit {max_silence_ratio:.0%}). "
            "Check that the microphone was actually recording."
        )
    if dc_offset > max_dc_offset:
        errors.append(
            f"Severe DC offset ({dc_offset:.3f} > {max_dc_offset:.3f}); "
            "remove the offset or re-record with a different interface."
        )

    # --- Actionable warnings --------------------------------------------
    if sr != SAMPLE_RATE:
        warnings.append(
            f"Sample rate is {sr} Hz, not {SAMPLE_RATE} Hz; it will be resampled during normalization."
        )
    if channels > 1:
        warnings.append(
            f"{channels} channels detected; audio will be downmixed to mono during normalization."
        )
    if rms < min_rms_dbfs:
        warnings.append(
            f"Very quiet audio (RMS {rms:.1f} dBFS < {min_rms_dbfs:.1f} dBFS); "
            "gain will be applied during normalization."
        )
    if rms > max_rms_dbfs:
        warnings.append(
            f"Very hot audio (RMS {rms:.1f} dBFS > {max_rms_dbfs:.1f} dBFS); "
            "check for clipping and consider lowering gain."
        )
    if snr < min_snr_db:
        warnings.append(
            f"Low SNR estimate ({snr:.1f} dB < {min_snr_db:.1f} dB); "
            "background noise may hurt transcription accuracy."
        )
    if 0.0 < clipped_fraction <= max_clip_fraction:
        warnings.append(f"Mild clipping on {clipped_fraction:.3%} of samples.")
    if max_dc_offset >= dc_offset > 0.02:
        warnings.append(f"Noticeable DC offset ({dc_offset:.3f}); it will be removed during normalization.")
    if max_silence_ratio >= silence_ratio > 0.6:
        warnings.append(
            f"High silence ratio ({silence_ratio:.1%}); long pauses will be trimmed by VAD."
        )

    return AudioQCReport(
        path=str(path),
        duration_s=duration_s,
        sample_rate=int(sr),
        channels=int(channels),
        rms_dbfs=rms,
        peak_dbfs=peak,
        clipped_fraction=clipped_fraction,
        snr_estimate_db=snr,
        silence_ratio=silence_ratio,
        dc_offset=dc_offset,
        passed=not errors,
        warnings=warnings,
        errors=errors,
    )


def discover_audio_files(input_dir: str | Path) -> list[Path]:
    """Recursively find supported audio files, sorted for determinism."""
    root = Path(input_dir)
    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    ]
    return sorted(files)


def _infer_session_key(path: Path, root: Path) -> str:
    try:
        rel = path.resolve().relative_to(root.resolve())
    except ValueError:
        rel = Path(path.name)
    if len(rel.parts) > 1:
        return rel.parts[-2]
    stem = path.stem
    for suffix in ("_part", "_take"):
        marker = stem.lower().rfind(suffix)
        if marker > 0 and stem[marker + len(suffix):].isdigit():
            stem = stem[:marker]
            break
    return stem or path.stem


def run_preflight_qc(
    input_dir: str | Path,
    output_json: str | Path | None = None,
    **inspect_kwargs: object,
) -> dict:
    """Inspect every audio file under ``input_dir`` and aggregate the results."""
    root = Path(input_dir)
    files = discover_audio_files(root)
    reports = [inspect_audio_file(p, **inspect_kwargs) for p in files]  # type: ignore[arg-type]

    pass_count = sum(1 for r in reports if r.passed)
    fail_count = len(reports) - pass_count
    warn_count = sum(1 for r in reports if r.passed and r.warnings)
    total_duration = float(sum(r.duration_s for r in reports if r.passed))
    sessions = {_infer_session_key(Path(r.path), root) for r in reports if r.passed}

    summary = {
        "input_dir": str(root),
        "num_files": len(reports),
        "num_readable": sum(1 for r in reports if r.sample_rate > 0),
        "pass_count": pass_count,
        "warn_count": warn_count,
        "fail_count": fail_count,
        "total_duration_s": total_duration,
        "inferred_session_count": len(sessions),
        "reports": [asdict(r) for r in reports],
    }
    if output_json is not None:
        save_json(summary, output_json)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m voice_train.audio_qc",
        description="Pre-flight audio QC for a raw dictation directory.",
    )
    parser.add_argument("--input-dir", required=True, help="Directory of raw audio recordings.")
    parser.add_argument("--output", default=None, help="Path to write the JSON QC report.")
    parser.add_argument("--min-duration-s", type=float, default=1.0)
    parser.add_argument("--max-clip-fraction", type=float, default=0.005)
    parser.add_argument("--min-snr-db", type=float, default=10.0)
    parser.add_argument("--max-silence-ratio", type=float, default=0.85)
    parser.add_argument("--max-dc-offset", type=float, default=0.05)
    parser.add_argument("--min-rms-dbfs", type=float, default=-42.0)
    parser.add_argument("--max-rms-dbfs", type=float, default=-6.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    summary = run_preflight_qc(
        args.input_dir,
        output_json=args.output,
        min_duration_s=args.min_duration_s,
        max_clip_fraction=args.max_clip_fraction,
        min_snr_db=args.min_snr_db,
        max_silence_ratio=args.max_silence_ratio,
        max_dc_offset=args.max_dc_offset,
        min_rms_dbfs=args.min_rms_dbfs,
        max_rms_dbfs=args.max_rms_dbfs,
    )
    print(
        f"QC complete: {summary['pass_count']} passed "
        f"({summary['warn_count']} with warnings), {summary['fail_count']} failed, "
        f"{summary['total_duration_s']:.1f}s usable audio across "
        f"{summary['inferred_session_count']} session(s)."
    )
    readable = summary["num_readable"]
    if summary["num_files"] == 0 or readable == 0 or summary["pass_count"] == 0:
        print("No usable audio files found.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
