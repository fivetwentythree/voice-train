"""Raw audio -> training dataset pipeline for voice personalization.

Stages
------
1. Normalize any recording to 16 kHz mono PCM_16 while preserving the natural
   room/microphone acoustics (no aggressive denoising or loudness compression).
2. Slice long recordings with VAD, merging natural phrases and hard-splitting
   anything that would exceed the model's training limit.
3. Pre-transcribe, then hand the user a plain-English CSV to review/correct.
4. Ingest the reviewed CSV and produce session-atomic train/val/test splits with
   ironclad leakage assertions.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from voice_train.audio_qc import discover_audio_files, run_preflight_qc
from voice_train.contracts import (
    MAX_TRAINING_CLIP_SEC,
    PINNED_BASE_MODEL_ID,
    PINNED_BASE_MODEL_REV,
    SAMPLE_RATE,
    SplitLeakageError,
    UtteranceRecord,
    compute_text_hash,
    normalize_for_leakage_hash,
    normalize_transcript_for_eval,
    read_utterances_jsonl,
    save_json,
    write_utterances_jsonl,
)

REVIEW_CSV_COLUMNS: tuple[str, ...] = (
    "utterance_id",
    "session_id",
    "wav_path",
    "duration_s",
    "pre_transcript",
    "corrected_text",
    "drop",
    "notes",
)

_DB_EPS = 1e-10
_FRAME_S = 0.02
_HF_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Audio I/O & normalization
# ---------------------------------------------------------------------------


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _decode_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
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


def _read_audio_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Read any supported audio file as a mono float32 signal."""
    path = Path(path)
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as sf_error:
        if not _ffmpeg_available():
            raise RuntimeError(f"Could not read audio file {path}: {sf_error}") from sf_error
        data, sr = _decode_with_ffmpeg(path)
    if data.size == 0 or sr <= 0:
        raise RuntimeError(f"Audio file {path} contains no samples")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Audio file {path} contains non-finite (NaN or Inf) samples")
    mono = data.mean(axis=1).astype(np.float32)
    return mono, int(sr)


def _resample(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return x
    divisor = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // divisor
    down = int(src_sr) // divisor
    return signal.resample_poly(x, up, down).astype(np.float32)


def normalize_audio_to_wav16k(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    highpass_hz: float = 30.0,
    target_sr: int = SAMPLE_RATE,
) -> Path:
    """Convert any input audio to 16 kHz mono PCM_16 WAV with minimal processing.

    Only gentle DC removal, an optional 30 Hz high-pass (rumble/DC, well below
    the speech band) and a safety peak guard are applied. No denoising, no
    loudness compression: the domain must stay as close to live dictation as
    possible.
    """
    audio, sr = _read_audio_mono(src_path)
    audio = _resample(audio, sr, target_sr)
    audio = audio.astype(np.float64)

    if highpass_hz and highpass_hz > 0 and audio.size:
        nyquist = target_sr / 2.0
        if 0 < highpass_hz < nyquist:
            sos = signal.butter(2, highpass_hz / nyquist, btype="highpass", output="sos")
            try:
                audio = signal.sosfiltfilt(sos, audio)
            except ValueError:
                # Signal too short for zero-phase filtering; a one-way filter is safe.
                audio = signal.sosfilt(sos, audio)

    audio = audio - float(np.mean(audio)) if audio.size else audio
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = audio * (0.99 / peak)

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), audio.astype(np.float32), target_sr, subtype="PCM_16")
    return dst


# ---------------------------------------------------------------------------
# Session inference
# ---------------------------------------------------------------------------


def _looks_like_session_dir(name: str) -> bool:
    lowered = name.lower()
    if re.match(r"^sess(ion)?([_-]|$)", lowered):
        return True
    if re.match(r"^(day|batch|rec|take|run)[_-]?\d", lowered):
        return True
    return bool(re.match(r"^\d{4}[-_]\d{2}", lowered))


def infer_session_id(audio_path: str | Path, root_dir: str | Path | None = None) -> str:
    """Infer a session id from a file's location, falling back to its stem."""
    path = Path(audio_path)
    stem = path.stem
    stripped = re.sub(r"_(part|take)\d+$", "", stem, flags=re.IGNORECASE)
    stem = stripped or stem

    if root_dir is not None:
        try:
            rel = path.resolve().relative_to(Path(root_dir).resolve())
        except ValueError:
            rel = Path(path.name)
        if len(rel.parts) >= 2:
            return rel.parts[-2]
        return stem

    parent = path.parent
    if parent.name and _looks_like_session_dir(parent.name):
        return parent.name
    return stem


# ---------------------------------------------------------------------------
# VAD
# ---------------------------------------------------------------------------


def _frame_rms(x: np.ndarray, frame_len: int) -> np.ndarray:
    if x.size == 0:
        return np.zeros(0, dtype=np.float64)
    n_frames = x.size // frame_len
    if n_frames == 0:
        return np.array([float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))])
    frames = x[: n_frames * frame_len].reshape(n_frames, frame_len).astype(np.float64)
    return np.sqrt(np.mean(frames**2, axis=1))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _energy_vad(
    y: np.ndarray,
    sr: int,
    *,
    frame_ms: float = 20.0,
    hangover_ms: float = 200.0,
    min_speech_ms: float = 150.0,
) -> list[tuple[int, int]]:
    """Deterministic adaptive-threshold VAD with hangover bridging."""
    frame_len = max(1, round(sr * frame_ms / 1000.0))
    rms = _frame_rms(y, frame_len)
    if rms.size == 0:
        return []
    db = 20.0 * np.log10(np.maximum(rms, _DB_EPS))
    noise_db = float(np.percentile(db, 10))
    speech_db = float(np.percentile(db, 90))
    if speech_db - noise_db < 6.0:
        # Continuous speech (or pure silence): there is no quiet floor to
        # separate. Treat clearly audible frames as speech, nothing otherwise.
        if speech_db <= -45.0:
            return []
        active = db > (speech_db - 12.0)
    else:
        threshold = noise_db + max(6.0, 0.35 * (speech_db - noise_db))
        active = db > threshold

    hangover_frames = max(1, round(hangover_ms / frame_ms))
    merged: list[tuple[int, int]] = []
    for start, end in _runs(active):
        if merged and start - merged[-1][1] <= hangover_frames:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    min_frames = max(1, round(min_speech_ms / frame_ms))
    segments: list[tuple[int, int]] = []
    for start, end in merged:
        if end - start < min_frames:
            continue
        s = start * frame_len
        e = min(len(y), end * frame_len)
        if e > s:
            segments.append((s, e))
    return segments


def _silero_vad(y: np.ndarray, sr: int) -> list[tuple[int, int]]:
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:  # pragma: no cover - requires optional deps
        raise ImportError(
            "vad_backend='silero' requires `silero-vad` and `torch`; "
            "install them or use vad_backend='energy'."
        ) from exc

    model = _HF_CACHE.get("_silero_model")
    if model is None:
        model = load_silero_vad()
        _HF_CACHE["_silero_model"] = model
    wav = torch.from_numpy(y.astype(np.float32))
    timestamps = get_speech_timestamps(wav, model, sampling_rate=sr, return_seconds=False)
    return [(int(t["start"]), int(t["end"])) for t in timestamps]


def _run_vad(y: np.ndarray, sr: int, backend: str) -> list[tuple[int, int]]:
    backend = backend.lower()
    if backend == "auto":
        has_silero = (
            importlib.util.find_spec("silero_vad") is not None
            and importlib.util.find_spec("torch") is not None
        )
        backend = "silero" if has_silero else "energy"
    if backend == "silero":
        return _silero_vad(y, sr)
    if backend == "energy":
        return _energy_vad(y, sr)
    raise ValueError(f"Unknown vad_backend {backend!r}; expected 'auto', 'silero' or 'energy'.")


def _pad_segments(
    segments: Iterable[tuple[int, int]], pad: int, n_samples: int
) -> list[tuple[int, int]]:
    padded: list[tuple[int, int]] = []
    for start, end in segments:
        s = max(0, start - pad)
        e = min(n_samples, end + pad)
        if e > s:
            padded.append((s, e))
    return padded


def _merge_segments(
    segments: Iterable[tuple[int, int]],
    *,
    sr: int,
    merge_gap_s: float,
    max_merged_s: float,
) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    max_len = round(max_merged_s * sr)
    gap_limit = round(merge_gap_s * sr)
    for start, end in segments:
        if merged and start - merged[-1][1] <= gap_limit and end - merged[-1][0] <= max_len:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _hard_split(
    segments: Iterable[tuple[int, int]],
    frame_rms: np.ndarray,
    frame_len: int,
    sr: int,
    *,
    max_speech_s: float,
    min_speech_s: float,
) -> list[tuple[int, int]]:
    """Split over-long speech at the quietest feasible interior valley.

    Every returned segment is guaranteed to lie in ``[min_speech_s, max_speech_s]``.
    """
    max_len = math.floor(max_speech_s * sr)
    min_len = math.ceil(min_speech_s * sr)
    if min_len < 1 or max_len <= min_len:
        raise ValueError(
            f"Sample-level bounds invalid for sr={sr}: min_len={min_len}, max_len={max_len}."
        )
    out: list[tuple[int, int]] = []

    for start, end in segments:
        cur = start
        while end - cur > max_len:
            remaining = end - cur
            k = math.ceil(remaining / max_len)
            # Feasible cut interval so current chunk and remaining (k-1) chunks all fit [min_len, max_len].
            low = max(cur + min_len, end - (k - 1) * max_len)
            high = min(cur + max_len, end - (k - 1) * min_len)
            if low > high:
                # Impossible to partition exact remainder with all pieces >= min_len; take max_len
                # so the emitted piece strictly obeys [min_len, max_len] and progress is guaranteed.
                split = cur + max_len
            else:
                valley_low = max(low, cur + max_len // 2)
                search_low = valley_low if valley_low <= high else low
                f0 = max(0, search_low // frame_len)
                f1 = min(frame_rms.size, max(f0 + 1, (high // frame_len) + 1))
                if f1 <= f0:
                    split = search_low
                else:
                    valley = f0 + int(np.argmin(frame_rms[f0:f1]))
                    split = min(max(valley * frame_len, search_low), high)
            out.append((cur, split))
            cur = split
        if end - cur >= min_len:
            out.append((cur, end))
    return out


def _sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return slug or "rec"


def slice_audio_vad(
    wav_path: str | Path,
    out_dir: str | Path,
    session_id: str,
    *,
    min_speech_s: float = 1.2,
    max_speech_s: float = MAX_TRAINING_CLIP_SEC,
    target_chunk_s: float = 18.0,
    merge_gap_s: float = 0.75,
    speech_pad_ms: float = 250.0,
    vad_backend: str = "auto",
    language: str = "en",
    transcript_mode: str = "verbatim",
    recording_id: str | None = None,
    source_audio: str | Path | None = None,
) -> list[UtteranceRecord]:
    """Slice one recording into speech clips with prosody-preserving boundaries."""
    if max_speech_s > MAX_TRAINING_CLIP_SEC:
        raise ValueError(
            f"max_speech_s={max_speech_s} exceeds MAX_TRAINING_CLIP_SEC="
            f"{MAX_TRAINING_CLIP_SEC}; the model rejects longer training chunks."
        )
    if max_speech_s <= 0 or min_speech_s <= 0 or min_speech_s >= max_speech_s:
        raise ValueError("Require 0 < min_speech_s < max_speech_s.")
    min_len = math.ceil(min_speech_s * SAMPLE_RATE)
    max_len = math.floor(max_speech_s * SAMPLE_RATE)
    if min_len < 1 or max_len <= min_len:
        raise ValueError(
            f"Duration bounds too small at {SAMPLE_RATE} Hz: "
            f"min_speech_s={min_speech_s}, max_speech_s={max_speech_s}."
        )

    y, sr = _read_audio_mono(wav_path)
    if sr != SAMPLE_RATE:
        y = _resample(y, sr, SAMPLE_RATE)
        sr = SAMPLE_RATE

    segments = _run_vad(y, sr, vad_backend)
    pad = round(sr * speech_pad_ms / 1000.0)
    segments = _pad_segments(segments, pad, len(y))
    segments = _merge_segments(
        segments,
        sr=sr,
        merge_gap_s=merge_gap_s,
        max_merged_s=min(target_chunk_s, max_speech_s),
    )

    frame_len = max(1, round(sr * _FRAME_S))
    frame_rms = _frame_rms(y, frame_len)
    segments = [(s, e) for s, e in segments if e - s >= min_len]
    segments = _hard_split(
        segments,
        frame_rms,
        frame_len,
        sr,
        max_speech_s=max_speech_s,
        min_speech_s=min_speech_s,
    )

    rec_slug = _sanitize_slug(recording_id or Path(wav_path).stem)
    resolved_source = str(source_audio if source_audio is not None else wav_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    records: list[UtteranceRecord] = []
    for idx, (start, end) in enumerate(segments):
        clip_path = out_root / f"{session_id}__{rec_slug}_{idx:04d}.wav"
        sf.write(str(clip_path), y[start:end], sr, subtype="PCM_16")
        records.append(
            UtteranceRecord(
                utterance_id=f"{session_id}__{rec_slug}_u{idx:04d}",
                session_id=session_id,
                source_audio=resolved_source,
                wav_path=str(clip_path),
                start_s=start / sr,
                end_s=end / sr,
                duration_s=(end - start) / sr,
                language=language,
                transcript_mode=transcript_mode,
                qc_passed=True,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Transcription & human review workflow
# ---------------------------------------------------------------------------


def make_hf_transcriber(
    model_id: str = PINNED_BASE_MODEL_ID,
    model_revision: str = PINNED_BASE_MODEL_REV,
    *,
    device: str | None = None,
) -> Callable[..., str]:
    """Build a lazy Hugging Face transcriber callable for the Cohere ASR model.

    Heavy ML packages are imported only when the returned callable runs, so this
    module imports cleanly in the local ``[dev]`` environment.
    """

    def transcribe(
        wav_path: str | Path,
        *,
        language: str = "en",
        transcript_mode: str = "verbatim",
    ) -> str:  # pragma: no cover - requires Colab-only deps
        try:
            import torch
            from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "HF transcription requires `transformers` and `torch`; "
                "install the colab extra (`pip install .[colab]`)."
            ) from exc

        cache_key = f"{model_id}@{model_revision}"
        cached = _HF_CACHE.get(cache_key)
        if cached is None:
            processor = AutoProcessor.from_pretrained(model_id, revision=model_revision)
            model = CohereAsrV2ForConditionalGeneration.from_pretrained(
                model_id, revision=model_revision
            )
            target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(target_device).eval()
            cached = (processor, model, target_device)
            _HF_CACHE[cache_key] = cached
        processor, model, target_device = cached

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        waveform = audio.mean(axis=1)
        if sr != SAMPLE_RATE:
            waveform = _resample(waveform, sr, SAMPLE_RATE)
            sr = SAMPLE_RATE

        inputs = processor.apply_transcription_request(
            audio=waveform,
            sampling_rate=sr,
            language=language,
            transcript_mode=transcript_mode,
            return_tensors="pt",
        )
        audio_chunk_index = inputs.pop("audio_chunk_index", None)
        model_dtype = getattr(model, "dtype", None)
        moved: dict[str, Any] = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                if torch.is_floating_point(v) and model_dtype is not None:
                    moved[k] = v.to(device=target_device, dtype=model_dtype)
                else:
                    moved[k] = v.to(device=target_device)
            else:
                moved[k] = v
        with torch.no_grad():
            generated = model.generate(**moved)
        if audio_chunk_index is not None:
            decoded = processor.decode(
                generated,
                skip_special_tokens=True,
                audio_chunk_index=audio_chunk_index,
            )
            return (decoded[0] if isinstance(decoded, list) else decoded).strip()
        return processor.decode(generated[0], skip_special_tokens=True).strip()

    return transcribe


def _write_review_csv(records: Iterable[UtteranceRecord], path: str | Path) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "utterance_id": rec.utterance_id,
                    "session_id": rec.session_id,
                    "wav_path": rec.wav_path,
                    "duration_s": f"{rec.duration_s:.3f}",
                    "pre_transcript": rec.raw_pre_transcript,
                    "corrected_text": "",
                    "drop": "0",
                    "notes": "",
                }
            )
    return dest


def pretranscribe_utterances(
    records: list[UtteranceRecord],
    transcriber: Callable[..., str],
    review_csv_path: str | Path,
    manifest_path: str | Path,
) -> list[UtteranceRecord]:
    """Run pre-transcription, then emit a manifest and a human-review CSV."""
    updated: list[UtteranceRecord] = []
    for rec in records:
        text = transcriber(
            rec.wav_path,
            language=rec.language,
            transcript_mode=rec.transcript_mode,
        )
        updated.append(replace(rec, raw_pre_transcript=(text or "").strip()))

    write_utterances_jsonl(updated, manifest_path)
    _write_review_csv(updated, review_csv_path)
    return updated


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "y"}


def ingest_reviewed_csv(
    manifest_path: str | Path,
    review_csv_path: str | Path,
    out_manifest_path: str | Path,
) -> list[UtteranceRecord]:
    """Merge human corrections from the review CSV into a final manifest."""
    manifest = {rec.utterance_id: rec for rec in read_utterances_jsonl(manifest_path)}
    reviewed: list[UtteranceRecord] = []
    seen_ids: set[str] = set()
    required_cols = {"utterance_id", "pre_transcript", "corrected_text", "drop"}

    with Path(review_csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        missing_cols = required_cols - fieldnames
        if missing_cols:
            raise ValueError(
                f"Review CSV {review_csv_path} is missing required columns: "
                f"{sorted(missing_cols)} (found {sorted(fieldnames)})."
            )
        for row_num, row in enumerate(reader, start=2):
            utterance_id = (row.get("utterance_id") or "").strip()
            if not utterance_id:
                raise ValueError(f"Review CSV row {row_num} has an empty utterance_id.")
            if utterance_id not in manifest:
                raise ValueError(
                    f"Review CSV row {row_num} references unknown utterance_id {utterance_id!r}."
                )
            if utterance_id in seen_ids:
                raise ValueError(
                    f"Review CSV row {row_num} duplicates utterance_id {utterance_id!r}."
                )
            seen_ids.add(utterance_id)
            if _truthy(row.get("drop")):
                continue
            base = manifest[utterance_id]
            pre = (row.get("pre_transcript") or base.raw_pre_transcript or "").strip()
            corrected = (row.get("corrected_text") or "").strip()
            final_text = corrected or pre
            if not final_text:
                continue
            if base.duration_s > MAX_TRAINING_CLIP_SEC:
                raise ValueError(
                    f"Utterance {utterance_id} is {base.duration_s:.2f}s, longer than "
                    f"MAX_TRAINING_CLIP_SEC={MAX_TRAINING_CLIP_SEC}s."
                )
            reviewed.append(
                replace(
                    base,
                    raw_pre_transcript=pre,
                    reference_text=final_text,
                    normalized_text=normalize_transcript_for_eval(final_text),
                    text_hash=compute_text_hash(final_text),
                )
            )

    write_utterances_jsonl(reviewed, out_manifest_path)
    return reviewed


# ---------------------------------------------------------------------------
# Session-level splitting & leakage assertions
# ---------------------------------------------------------------------------


def split_sessions(
    records: list[UtteranceRecord],
    *,
    train_ratio: float = 0.75,
    val_ratio: float = 0.125,
    test_ratio: float = 0.125,
    seed: int = 42,
    require_min_sessions: int = 3,
) -> dict[str, list[UtteranceRecord]]:
    """Split records atomically by session, balancing duration across splits."""
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    for name, ratio in ratios.items():
        if ratio < 0:
            raise ValueError(f"{name}_ratio must be non-negative, got {ratio}")
    total_ratio = sum(ratios.values())
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    sessions: dict[str, list[UtteranceRecord]] = {}
    for rec in records:
        sessions.setdefault(rec.session_id, []).append(rec)
    active_splits = tuple(name for name in ("train", "val", "test") if ratios[name] > 0.0)
    min_needed = max(require_min_sessions, len(active_splits))
    if len(sessions) < min_needed:
        raise ValueError(
            f"Need at least {min_needed} distinct sessions for a leak-free "
            f"split, found {len(sessions)}."
        )

    durations = {
        sid: float(sum(r.duration_s for r in recs)) for sid, recs in sessions.items()
    }
    total_duration = sum(durations.values()) or 1.0

    import random

    rng = random.Random(seed)
    shuffled = sorted(sessions)
    rng.shuffle(shuffled)

    assigned: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    load = {"train": 0.0, "val": 0.0, "test": 0.0}
    # Guarantee at least one session per active (non-zero ratio) split.
    for name in active_splits:
        sid = shuffled.pop(0)
        assigned[name].append(sid)
        load[name] += durations[sid]

    targets = {name: ratios[name] * total_duration for name in active_splits}
    for sid in sorted(shuffled, key=lambda s: durations[s], reverse=True):
        def deficit(name: str) -> float:
            target = targets[name]
            return (target - load[name]) / target

        best = max(active_splits, key=deficit)
        assigned[best].append(sid)
        load[best] += durations[sid]

    splits: dict[str, list[UtteranceRecord]] = {}
    for name in ("train", "val", "test"):
        session_ids = set(assigned[name])
        split_records: list[UtteranceRecord] = []
        for rec in records:
            if rec.session_id in session_ids:
                split_records.append(replace(rec, split=name))  # type: ignore[arg-type]
        splits[name] = split_records

    assert_no_split_leakage(splits)
    return splits


def _leak_text(rec: UtteranceRecord) -> str:
    if rec.reference_text:
        return normalize_for_leakage_hash(rec.reference_text)
    if rec.normalized_text:
        return normalize_for_leakage_hash(rec.normalized_text)
    return ""


def _normalized_source(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path))) if path else ""


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def assert_no_split_leakage(
    splits: dict[str, list[UtteranceRecord]],
    *,
    ngram_size: int = 5,
    jaccard_threshold: float = 0.70,
    min_words_for_jaccard: int = 4,
) -> None:
    """Assert no session, source-file, exact-text or phrase leakage across splits."""
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for left_name, right_name in pairs:
        left = splits.get(left_name, [])
        right = splits.get(right_name, [])

        left_sessions = {r.session_id: r.utterance_id for r in left}
        left_sources = {_normalized_source(r.source_audio): r.utterance_id for r in left}
        left_texts = {_leak_text(r): r.utterance_id for r in left if _leak_text(r)}

        for rec in right:
            if rec.session_id in left_sessions:
                raise SplitLeakageError(
                    f"Split leakage between '{left_name}' and '{right_name}': shared "
                    f"session_id {rec.session_id!r} (utterances "
                    f"{left_sessions[rec.session_id]!r} and {rec.utterance_id!r})."
                )
            source = _normalized_source(rec.source_audio)
            if source and source in left_sources:
                raise SplitLeakageError(
                    f"Split leakage between '{left_name}' and '{right_name}': shared "
                    f"source_audio {source!r} (utterances "
                    f"{left_sources[source]!r} and {rec.utterance_id!r})."
                )
            text = _leak_text(rec)
            if text and text in left_texts:
                raise SplitLeakageError(
                    f"Split leakage between '{left_name}' and '{right_name}': duplicate "
                    f"normalized transcript (utterances {left_texts[text]!r} and "
                    f"{rec.utterance_id!r})."
                )

        # Phrase-level leakage (n-gram and near-duplicate Jaccard).
        for left_rec in left:
            l_text = _leak_text(left_rec)
            if not l_text:
                continue
            l_tokens = l_text.split()
            l_ngrams = _ngrams(l_tokens, ngram_size)
            l_words = set(l_tokens)
            for right_rec in right:
                r_text = _leak_text(right_rec)
                if not r_text:
                    continue
                r_tokens = r_text.split()
                r_words = set(r_tokens)
                if (
                    len(l_tokens) >= ngram_size
                    and len(r_tokens) >= ngram_size
                    and l_ngrams & _ngrams(r_tokens, ngram_size)
                ):
                    shared = min(l_ngrams & _ngrams(r_tokens, ngram_size))
                    raise SplitLeakageError(
                        f"Split leakage between '{left_name}' and '{right_name}': shared "
                        f"{ngram_size}-gram {' '.join(shared)!r} (utterances "
                        f"{left_rec.utterance_id!r} and {right_rec.utterance_id!r})."
                    )
                union = l_words | r_words
                if len(union) >= min_words_for_jaccard:
                    jaccard = len(l_words & r_words) / len(union)
                    if jaccard >= jaccard_threshold:
                        raise SplitLeakageError(
                            f"Split leakage between '{left_name}' and '{right_name}': "
                            f"near-duplicate phrase (Jaccard {jaccard:.2f} >= "
                            f"{jaccard_threshold:.2f}; utterances {left_rec.utterance_id!r} "
                            f"and {right_rec.utterance_id!r})."
                        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cmd_prepare(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    qc = run_preflight_qc(input_dir, output_json=work_dir / "qc_report.json")
    passed = {
        str(Path(r["path"]).resolve())
        for r in qc["reports"]
        if r["passed"]
    }
    print(
        f"QC: {qc['pass_count']} passed / {qc['fail_count']} failed, "
        f"{qc['total_duration_s']:.1f}s usable."
    )

    records: list[UtteranceRecord] = []
    allocated_rec_ids: dict[str, set[str]] = {}
    for audio_path in discover_audio_files(input_dir):
        if str(audio_path.resolve()) not in passed:
            continue
        session_id = infer_session_id(audio_path, input_dir)
        used = allocated_rec_ids.setdefault(session_id, set())
        base_slug = _sanitize_slug(audio_path.stem)
        rec_id = base_slug
        suffix = 1
        while rec_id in used:
            rec_id = f"{base_slug}_{suffix}"
            suffix += 1
        used.add(rec_id)
        normalized = normalize_audio_to_wav16k(
            audio_path,
            work_dir / "normalized" / session_id / f"{rec_id}.wav",
        )
        records.extend(
            slice_audio_vad(
                normalized,
                work_dir / "clips" / session_id,
                session_id,
                max_speech_s=args.max_clip_sec,
                vad_backend=args.vad_backend,
                language=args.language,
                transcript_mode=args.transcript_mode,
                recording_id=rec_id,
                source_audio=audio_path,
            )
        )

    manifest_path = work_dir / "manifest_raw.jsonl"
    review_csv = work_dir / "review_transcripts.csv"
    if args.pretranscribe and records:
        transcriber = make_hf_transcriber(args.model_id, args.model_rev)
        pretranscribe_utterances(records, transcriber, review_csv, manifest_path)
    else:
        write_utterances_jsonl(records, manifest_path)
        _write_review_csv(records, review_csv)

    print(
        f"Wrote {len(records)} utterances to {manifest_path} and {review_csv}."
    )
    return 0 if records else 2


def _cmd_split(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = ingest_reviewed_csv(
        args.manifest,
        args.review_csv,
        out_dir / "manifest_reviewed.jsonl",
    )
    splits = split_sessions(
        records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    assert_no_split_leakage(splits)

    summary: dict[str, Any] = {}
    for name, recs in splits.items():
        write_utterances_jsonl(recs, out_dir / f"{name}.jsonl")
        summary[name] = {
            "num_utterances": len(recs),
            "total_duration_s": float(sum(r.duration_s for r in recs)),
            "num_sessions": len({r.session_id for r in recs}),
            "sessions": sorted({r.session_id for r in recs}),
        }
    save_json(summary, out_dir / "split_summary.json")
    for name in ("train", "val", "test"):
        print(
            f"{name}: {summary[name]['num_utterances']} utterances, "
            f"{summary[name]['total_duration_s']:.1f}s, "
            f"{summary[name]['num_sessions']} session(s)."
        )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m voice_train.dataset_pipeline",
        description="Build, review and split a personalization dataset.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="QC, normalize, slice and pre-transcribe raw audio.")
    prepare.add_argument("--input-dir", required=True)
    prepare.add_argument("--work-dir", required=True)
    prepare.add_argument("--language", default="en")
    prepare.add_argument("--transcript-mode", default="verbatim")
    prepare.add_argument("--max-clip-sec", type=float, default=MAX_TRAINING_CLIP_SEC)
    prepare.add_argument("--vad-backend", default="auto", choices=["auto", "silero", "energy"])
    prepare.add_argument("--pretranscribe", action="store_true")
    prepare.add_argument("--model-id", default=PINNED_BASE_MODEL_ID)
    prepare.add_argument("--model-rev", default=PINNED_BASE_MODEL_REV)
    prepare.set_defaults(func=_cmd_prepare)

    split = sub.add_parser("split", help="Ingest reviewed CSV and produce session-atomic splits.")
    split.add_argument("--manifest", required=True)
    split.add_argument("--review-csv", required=True)
    split.add_argument("--out-dir", required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--train-ratio", type=float, default=0.75)
    split.add_argument("--val-ratio", type=float, default=0.125)
    split.add_argument("--test-ratio", type=float, default=0.125)
    split.set_defaults(func=_cmd_split)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
