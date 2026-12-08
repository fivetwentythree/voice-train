"""General-speech replay and held-out general-evaluation set preparation.

Replay utterances are mixed into the personal fine-tuning epochs at a small ratio
to combat catastrophic forgetting, while a strictly disjoint general-evaluation
split tracks whether general ASR quality regressed.  Both sets use the open,
non-gated ``openslr/librispeech_asr`` corpus via HF ``datasets`` streaming (lazily
imported), and every result is cached as JSONL + WAV so a Colab/Drive rerun resumes
instantly without touching the network.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from voice_train.contracts import (
    MAX_TRAINING_CLIP_SEC,
    MIN_TRAINING_CLIP_SEC,
    SAMPLE_RATE,
    UtteranceRecord,
    compute_text_hash,
    normalize_transcript_for_eval,
    read_utterances_jsonl,
    write_utterances_jsonl,
)

__all__ = ["mix_epoch_records", "prepare_replay_and_general_eval"]

StreamLoader = Callable[[str, str, str], Iterable[dict[str, Any]]]

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _default_hf_loader(dataset_name: str, dataset_config: str, split: str) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - colab-only dependency
        raise ImportError(
            "prepare_replay_and_general_eval needs the 'datasets' package for streaming "
            "LibriSpeech. Install it with `pip install '.[colab]'` or pass an injectable "
            "`loader=` for offline use."
        ) from exc
    return load_dataset(dataset_name, dataset_config, split=split, streaming=True)


def _read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return np.asarray(data, dtype=np.float32), int(sr)


def _read_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    import io

    import soundfile as sf

    data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    return np.asarray(data, dtype=np.float32), int(sr)


def _extract_audio(row: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Normalize the many shapes a streaming ASR row can carry into float32 mono.

    Supports ``datasets>=4.x`` ``AudioDecoder`` objects (``get_all_samples()``),
    legacy dicts (``array``, ``bytes``, ``path``), file paths, and raw ndarrays.
    """
    audio = row.get("audio", row.get("wav", row.get("file")))
    if audio is None:
        audio = row.get("array")
    if hasattr(audio, "get_all_samples"):
        samples = audio.get_all_samples()
        data = samples.data
        if hasattr(data, "detach"):
            data = data.detach().cpu().numpy()
        arr = np.asarray(data, dtype=np.float32)
        # torchcodec AudioSamples.data has shape (channels, time) when 2-D
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        elif arr.ndim > 2:
            arr = arr.reshape(-1)
        sr = int(getattr(samples, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
    elif isinstance(audio, dict):
        array = audio.get("array")
        sr = int(audio.get("sampling_rate", SAMPLE_RATE) or SAMPLE_RATE)
        if array is None and audio.get("bytes"):
            array, sr = _read_wav_bytes(audio["bytes"])
        elif array is None and audio.get("path"):
            array, sr = _read_wav(audio["path"])
        if array is None:
            raise ValueError("audio dict has neither 'array', 'bytes', nor 'path'")
        arr = np.asarray(array, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
    elif isinstance(audio, (bytes, bytearray)):
        arr, sr = _read_wav_bytes(bytes(audio))
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
    elif isinstance(audio, (str, Path)):
        arr, sr = _read_wav(audio)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
    else:
        arr = np.asarray(audio, dtype=np.float32)
        sr = int(row.get("sampling_rate", SAMPLE_RATE) or SAMPLE_RATE)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)

    if sr != SAMPLE_RATE and arr.size:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(SAMPLE_RATE, sr)
        arr = np.asarray(resample_poly(arr, SAMPLE_RATE // g, sr // g), dtype=np.float32)
        sr = SAMPLE_RATE
    return arr.astype(np.float32), sr


def _extract_text(row: dict[str, Any]) -> str:
    for key in ("text", "transcript", "sentence", "reference_text", "raw_pre_transcript"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _extract_speaker(row: dict[str, Any]) -> str:
    for key in ("speaker_id", "speaker", "client_id", "session_id"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return "unknown"


def _collect(
    stream: Iterable[dict[str, Any]],
    *,
    count: int,
    out_dir: Path,
    split: str,
    max_audio_sec: float,
    exclude_speakers: set[str],
    exclude_hashes: set[str],
) -> list[UtteranceRecord]:
    import soundfile as sf

    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[UtteranceRecord] = []
    seen_hashes = set(exclude_hashes)
    seen_names: set[str] = set()

    for row in stream:
        if len(records) >= count:
            break
        try:
            audio, _ = _extract_audio(row)
        except (OSError, ValueError, TypeError, RuntimeError):
            audio = None
        if audio is None or audio.size == 0:
            continue
        duration_s = audio.size / float(SAMPLE_RATE)
        if not (MIN_TRAINING_CLIP_SEC <= duration_s <= max_audio_sec):
            continue
        text = _extract_text(row)
        if not normalize_transcript_for_eval(text):
            continue
        speaker = _extract_speaker(row)
        if speaker in exclude_speakers:
            continue
        text_hash = compute_text_hash(text)
        if text_hash in seen_hashes:
            continue

        raw_id = row.get("id", row.get("utterance_id", len(records)))
        base = _SAFE_NAME_RE.sub("_", f"{speaker}-{raw_id}").strip("._-") or f"utt{len(records)}"
        name = base
        suffix = 1
        while name in seen_names:
            name = f"{base}-{suffix}"
            suffix += 1
        seen_names.add(name)

        wav_path = out_dir / f"{name}.wav"
        sf.write(str(wav_path), audio, SAMPLE_RATE, subtype="PCM_16")

        source = row.get("audio")
        if isinstance(source, dict):
            source = source.get("path", "")
        records.append(
            UtteranceRecord(
                utterance_id=name,
                session_id=speaker,
                source_audio=str(source or ""),
                wav_path=str(wav_path),
                start_s=0.0,
                end_s=float(duration_s),
                duration_s=float(duration_s),
                raw_pre_transcript=text,
                reference_text=text,
                split=split,  # type: ignore[arg-type]
                speaker_tag="replay",
            )
        )
        seen_hashes.add(text_hash)

    return records


def _reroot_wavs(records: list[UtteranceRecord], cache_dir: Path) -> list[UtteranceRecord]:
    """Re-point cached WAV paths when the cache directory moved (e.g. Drive mount)."""
    for rec in records:
        sub = "replay_wavs" if rec.split == "train" else "general_eval_wavs"
        candidate = cache_dir / sub / Path(rec.wav_path).name
        if candidate.exists():
            rec.wav_path = str(candidate)
    return records


def prepare_replay_and_general_eval(
    cache_dir: Path,
    *,
    replay_count: int = 200,
    eval_count: int = 100,
    dataset_name: str = "openslr/librispeech_asr",
    dataset_config: str = "clean",
    split_train: str = "train.100",
    split_eval: str = "test",
    max_audio_sec: float = MAX_TRAINING_CLIP_SEC,
    seed: int = 42,
    loader: StreamLoader | None = None,
) -> tuple[list[UtteranceRecord], list[UtteranceRecord]]:
    """Build (or load cached) disjoint replay-train and general-eval manifests.

    ``loader`` is an injectable ``(dataset_name, dataset_config, split) -> iterable``
    used by offline unit tests; by default it streams LibriSpeech via ``datasets``.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    replay_jsonl = cache_dir / "replay_train.jsonl"
    eval_jsonl = cache_dir / "general_eval.jsonl"

    if replay_jsonl.exists() and eval_jsonl.exists():
        replay = read_utterances_jsonl(replay_jsonl)
        general = read_utterances_jsonl(eval_jsonl)
        if replay and general:
            return _reroot_wavs(replay, cache_dir), _reroot_wavs(general, cache_dir)

    load_stream = loader or _default_hf_loader
    replay_records = _collect(
        load_stream(dataset_name, dataset_config, split_train),
        count=replay_count,
        out_dir=cache_dir / "replay_wavs",
        split="train",
        max_audio_sec=max_audio_sec,
        exclude_speakers=set(),
        exclude_hashes=set(),
    )
    general_records = _collect(
        load_stream(dataset_name, dataset_config, split_eval),
        count=eval_count,
        out_dir=cache_dir / "general_eval_wavs",
        split="test",
        max_audio_sec=max_audio_sec,
        exclude_speakers={r.session_id for r in replay_records},
        exclude_hashes={r.text_hash for r in replay_records},
    )

    rng = np.random.default_rng(seed)
    rng.shuffle(replay_records)
    rng.shuffle(general_records)
    write_utterances_jsonl(replay_records, replay_jsonl)
    write_utterances_jsonl(general_records, eval_jsonl)
    return replay_records, general_records


def mix_epoch_records(
    personal_records: list[UtteranceRecord],
    replay_records: list[UtteranceRecord],
    *,
    replay_ratio: float = 0.15,
    seed: int = 42,
) -> list[UtteranceRecord]:
    """Deterministically mix replay utterances into one epoch of personal data.

    The replay count targets ``round(len(personal) * ratio / (1 - ratio))`` so that
    replay is ``ratio`` of the mixed epoch.  ``seed`` is expected to be
    ``config.seed + epoch`` so a fresh permutation (and thus a different replay
    subset) is drawn every epoch; selections cycle cleanly when the target count
    exceeds the replay pool.
    """
    personal = list(personal_records)
    if not (0.0 < replay_ratio < 1.0) or not replay_records:
        return personal

    target = round(len(personal) * replay_ratio / (1.0 - replay_ratio))
    if target <= 0:
        return personal

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(replay_records)).tolist()
    picked = [replay_records[order[i % len(order)]] for i in range(target)]

    mixed = personal + picked
    rng.shuffle(mixed)
    return mixed
