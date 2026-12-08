"""Tests for normalization, VAD slicing, review workflow, splitting and leakage guards."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest
import soundfile as sf

from voice_train.contracts import (
    MAX_TRAINING_CLIP_SEC,
    SplitLeakageError,
    UtteranceRecord,
)
from voice_train.dataset_pipeline import (
    REVIEW_CSV_COLUMNS,
    assert_no_split_leakage,
    infer_session_id,
    ingest_reviewed_csv,
    main,
    normalize_audio_to_wav16k,
    pretranscribe_utterances,
    slice_audio_vad,
    split_sessions,
)

# ---------------------------------------------------------------------------
# Normalization & session inference
# ---------------------------------------------------------------------------


def test_normalize_stereo_48k_to_16k_mono_pcm16(
    tmp_path: Path, synthetic_stereo_48k_wav: Path
) -> None:
    dst = tmp_path / "normalized" / "out.wav"
    result = normalize_audio_to_wav16k(synthetic_stereo_48k_wav, dst)
    assert result == dst
    assert dst.exists()

    info = sf.info(str(dst))
    assert info.samplerate == 16000
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert abs(info.duration - 3.0) < 0.05


def test_normalize_preserves_signal_energy(
    tmp_path: Path, synthetic_clean_wav: Path
) -> None:
    dst = tmp_path / "clean_norm.wav"
    normalize_audio_to_wav16k(synthetic_clean_wav, dst)
    original, sr_in = sf.read(str(synthetic_clean_wav), dtype="float32")
    normalized, sr_out = sf.read(str(dst), dtype="float32")
    assert sr_in == sr_out == 16000
    # No loudness compression: output energy stays in the same ballpark.
    assert abs(len(normalized) - len(original)) <= 2
    assert 0.5 < (float((normalized**2).mean()) / float((original**2).mean())) < 2.0


def test_infer_session_id_nested_and_flat(tmp_path: Path) -> None:
    nested = tmp_path / "raw" / "session_01" / "take1_part2.wav"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"")
    assert infer_session_id(nested, root_dir=tmp_path / "raw") == "session_01"

    flat = tmp_path / "loose_file.wav"
    flat.write_bytes(b"")
    assert infer_session_id(flat) == "loose_file"


# ---------------------------------------------------------------------------
# VAD slicing
# ---------------------------------------------------------------------------


def test_vad_detects_burst_and_respects_padding(
    tmp_path: Path, synthetic_wav_factory
) -> None:
    wav = synthetic_wav_factory(
        "burst.wav", segments=[(1.0, 2.5)], total_duration_s=4.0, seed=11
    )
    records = slice_audio_vad(
        wav, tmp_path / "clips", "sess_a", vad_backend="energy", speech_pad_ms=250
    )
    assert len(records) == 1
    rec = records[0]
    assert rec.start_s <= 1.0
    assert rec.end_s >= 2.5
    assert rec.duration_s >= 1.2
    assert Path(rec.wav_path).exists()
    info = sf.info(rec.wav_path)
    assert info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"


def test_vad_merges_close_gaps_and_keeps_far_gaps(
    tmp_path: Path, synthetic_wav_factory
) -> None:
    close = synthetic_wav_factory(
        "close.wav", segments=[(0.5, 2.0), (2.3, 3.8)], total_duration_s=5.0, seed=12
    )
    merged = slice_audio_vad(
        close, tmp_path / "merged", "sess_close", vad_backend="energy", merge_gap_s=0.75
    )
    assert len(merged) == 1

    far = synthetic_wav_factory(
        "far.wav", segments=[(0.5, 2.0), (4.0, 6.0)], total_duration_s=6.5, seed=13
    )
    separated = slice_audio_vad(
        far, tmp_path / "separated", "sess_far", vad_backend="energy", merge_gap_s=0.75
    )
    assert len(separated) == 2


def test_vad_hard_splits_45s_continuous_speech(
    tmp_path: Path, synthetic_wav_factory
) -> None:
    wav = synthetic_wav_factory(
        "long_continuous.wav",
        segments=[(0.3, 44.5)],
        total_duration_s=45.0,
        amplitude=0.25,
        seed=14,
    )
    records = slice_audio_vad(
        wav,
        tmp_path / "long_clips",
        "sess_long",
        vad_backend="energy",
        max_speech_s=MAX_TRAINING_CLIP_SEC,
        target_chunk_s=18.0,
    )
    assert len(records) >= 2
    for rec in records:
        assert rec.duration_s <= MAX_TRAINING_CLIP_SEC
        assert rec.duration_s >= 1.2
        info = sf.info(rec.wav_path)
        assert info.frames <= int(MAX_TRAINING_CLIP_SEC * 16000)
    assert sum(r.duration_s for r in records) > 40.0


def test_vad_rejects_max_above_training_limit(
    tmp_path: Path, synthetic_wav_factory
) -> None:
    wav = synthetic_wav_factory("x.wav", segments=[(0.5, 2.0)], total_duration_s=3.0)
    with pytest.raises(ValueError, match="MAX_TRAINING_CLIP_SEC"):
        slice_audio_vad(
            wav, tmp_path / "clips", "s", vad_backend="energy",
            max_speech_s=MAX_TRAINING_CLIP_SEC + 0.1,
        )


# ---------------------------------------------------------------------------
# Pre-transcription + review CSV ingestion
# ---------------------------------------------------------------------------


def _make_records(count: int = 3) -> list[UtteranceRecord]:
    return [
        UtteranceRecord(
            utterance_id=f"u{i}",
            session_id="sess_1",
            source_audio="/raw/sess_1.wav",
            wav_path=f"/clips/u{i}.wav",
            start_s=float(i * 2),
            end_s=float(i * 2 + 2),
            duration_s=2.0,
        )
        for i in range(count)
    ]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REVIEW_CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def test_pretranscribe_and_ingest_review(tmp_path: Path) -> None:
    records = _make_records()
    canned = {"u0": "hello world", "u1": "second clip", "u2": "drop this one"}

    def transcriber(wav_path, *, language="en", transcript_mode="verbatim"):
        return canned[Path(wav_path).stem]

    manifest = tmp_path / "manifest_raw.jsonl"
    review = tmp_path / "review.csv"
    updated = pretranscribe_utterances(records, transcriber, review, manifest)

    assert [r.raw_pre_transcript for r in updated] == ["hello world", "second clip", "drop this one"]
    rows = _read_csv(review)
    assert len(rows) == 3
    assert list(rows[0].keys()) == list(REVIEW_CSV_COLUMNS)
    assert all(row["corrected_text"] == "" for row in rows)
    assert all(row["drop"] == "0" for row in rows)

    # User edits one row, leaves one unchanged, drops the third.
    rows[0]["corrected_text"] = "Hello, World!"
    rows[1]["corrected_text"] = ""
    rows[2]["drop"] = "1"
    _write_csv(review, rows)

    out_manifest = tmp_path / "manifest_reviewed.jsonl"
    reviewed = ingest_reviewed_csv(manifest, review, out_manifest)

    assert [r.utterance_id for r in reviewed] == ["u0", "u1"]
    assert reviewed[0].reference_text == "Hello, World!"
    assert reviewed[0].normalized_text == "hello world"
    assert reviewed[0].text_hash
    assert reviewed[1].reference_text == "second clip"
    assert out_manifest.exists()
    lines = [json.loads(line) for line in out_manifest.read_text().splitlines()]
    assert len(lines) == 2


# ---------------------------------------------------------------------------
# Session splitting
# ---------------------------------------------------------------------------


def test_split_sessions_is_session_atomic(multi_session_utterances) -> None:
    splits = split_sessions(multi_session_utterances, seed=7)
    assert set(splits) == {"train", "val", "test"}
    assert all(splits[name] for name in splits)

    session_to_split: dict[str, set[str]] = {}
    for name, records in splits.items():
        for rec in records:
            assert rec.split == name
            session_to_split.setdefault(rec.session_id, set()).add(name)
    assert session_to_split
    assert all(len(names) == 1 for names in session_to_split.values())

    total = sum(len(records) for records in splits.values())
    assert total == len(multi_session_utterances)


def test_split_sessions_rejects_too_few_sessions(multi_session_utterances) -> None:
    two_sessions = [r for r in multi_session_utterances if r.session_id in {"sess_2026_01", "sess_2026_02"}]
    with pytest.raises(ValueError, match="at least 3"):
        split_sessions(two_sessions)


# ---------------------------------------------------------------------------
# Leakage assertions
# ---------------------------------------------------------------------------


def _rec(
    uid: str,
    session: str,
    source: str,
    text: str,
) -> UtteranceRecord:
    return UtteranceRecord(
        utterance_id=uid,
        session_id=session,
        source_audio=source,
        wav_path=f"/clips/{uid}.wav",
        start_s=0.0,
        end_s=2.0,
        duration_s=2.0,
        reference_text=text,
    )


def test_no_leakage_on_real_multisession_split(multi_session_utterances) -> None:
    splits = split_sessions(multi_session_utterances, seed=3)
    assert_no_split_leakage(splits)  # must not raise


def test_leakage_shared_session_id() -> None:
    splits = {
        "train": [_rec("t1", "sess_x", "/a.wav", "alpha beta gamma delta epsilon zeta")],
        "val": [_rec("v1", "sess_x", "/b.wav", "completely different words here now")],
        "test": [],
    }
    with pytest.raises(SplitLeakageError, match="session_id"):
        assert_no_split_leakage(splits)


def test_leakage_shared_source_audio() -> None:
    splits = {
        "train": [_rec("t1", "sess_a", "/shared/raw.wav", "alpha beta gamma delta epsilon")],
        "val": [_rec("v1", "sess_b", "/shared/raw.wav", "totally unique sentence words")],
        "test": [],
    }
    with pytest.raises(SplitLeakageError, match="source_audio"):
        assert_no_split_leakage(splits)


def test_leakage_exact_transcript_case_and_punctuation() -> None:
    splits = {
        "train": [_rec("t1", "sess_a", "/a.wav", "Hello, World! This is a test.")],
        "val": [_rec("v1", "sess_b", "/b.wav", "hello world this is a test")],
        "test": [],
    }
    with pytest.raises(SplitLeakageError, match="duplicate normalized transcript"):
        assert_no_split_leakage(splits)


def test_leakage_shared_ngram() -> None:
    splits = {
        "train": [_rec("t1", "sess_a", "/a.wav", "the quick brown fox jumps over the lazy dog")],
        "val": [_rec("v1", "sess_b", "/b.wav", "the quick brown fox jumps high into the sky")],
        "test": [],
    }
    with pytest.raises(SplitLeakageError, match="5-gram"):
        assert_no_split_leakage(splits)


def test_leakage_high_jaccard_without_shared_ngram() -> None:
    splits = {
        "train": [_rec("t1", "sess_a", "/a.wav", "alpha bravo charlie delta echo foxtrot")],
        "val": [_rec("v1", "sess_b", "/b.wav", "foxtrot echo delta charlie bravo golf")],
        "test": [],
    }
    with pytest.raises(SplitLeakageError, match="Jaccard"):
        assert_no_split_leakage(splits)


# ---------------------------------------------------------------------------
# CLI smoke test
# ---------------------------------------------------------------------------


def test_split_cli_end_to_end(tmp_path: Path, multi_session_utterances) -> None:
    records = [replace(r, raw_pre_transcript=r.reference_text) for r in multi_session_utterances]
    manifest = tmp_path / "manifest_raw.jsonl"
    review = tmp_path / "review.csv"
    from voice_train.contracts import write_utterances_jsonl

    write_utterances_jsonl(records, manifest)
    from voice_train.dataset_pipeline import _write_review_csv

    _write_review_csv(records, review)

    out_dir = tmp_path / "splits"
    exit_code = main(
        [
            "split",
            "--manifest",
            str(manifest),
            "--review-csv",
            str(review),
            "--out-dir",
            str(out_dir),
            "--seed",
            "5",
        ]
    )
    assert exit_code == 0
    for name in ("train", "val", "test"):
        assert (out_dir / f"{name}.jsonl").exists()
    summary = json.loads((out_dir / "split_summary.json").read_text())
    assert set(summary) == {"train", "val", "test"}
    assert sum(v["num_utterances"] for v in summary.values()) == len(records)


# ---------------------------------------------------------------------------
# Regression tests for Phase 1 supervisor audit findings
# ---------------------------------------------------------------------------


def test_same_session_multiple_recordings_do_not_overwrite(
    tmp_path: Path, synthetic_wav_factory
) -> None:
    raw = tmp_path / "raw" / "session_01"
    raw.mkdir(parents=True)
    w1 = synthetic_wav_factory("rec_a.wav", segments=[(0.4, 2.2)], total_duration_s=3.0, seed=21)
    w2 = synthetic_wav_factory("rec_b.wav", segments=[(0.4, 2.2)], total_duration_s=3.0, seed=22)
    (raw / "take1.wav").write_bytes(w1.read_bytes())
    (raw / "take2.wav").write_bytes(w2.read_bytes())

    work = tmp_path / "work"
    exit_code = main(
        [
            "prepare",
            "--input-dir",
            str(tmp_path / "raw"),
            "--work-dir",
            str(work),
            "--vad-backend",
            "energy",
        ]
    )
    assert exit_code == 0
    from voice_train.contracts import read_utterances_jsonl

    recs = read_utterances_jsonl(work / "manifest_raw.jsonl")
    assert len(recs) == 2
    assert len({r.utterance_id for r in recs}) == 2
    assert len({r.wav_path for r in recs}) == 2
    assert all(Path(r.wav_path).exists() for r in recs)


def test_hard_split_enforces_min_duration_and_rejects_subsample_bounds(
    tmp_path: Path, synthetic_wav_factory
) -> None:
    wav = synthetic_wav_factory(
        "fifty.wav",
        segments=[(0.0, 50.0)],
        total_duration_s=50.0,
        amplitude=0.25,
        seed=31,
    )
    recs = slice_audio_vad(
        wav,
        tmp_path / "clips",
        "sess_50",
        min_speech_s=20.0,
        max_speech_s=28.0,
        target_chunk_s=28.0,
        vad_backend="energy",
    )
    assert len(recs) == 2
    for rec in recs:
        assert 20.0 <= rec.duration_s <= 28.0

    with pytest.raises(ValueError, match="Duration bounds too small"):
        slice_audio_vad(
            wav,
            tmp_path / "bad_clips",
            "sess_bad",
            min_speech_s=1e-6,
            max_speech_s=2e-6,
            vad_backend="energy",
        )


def test_ingest_reviewed_csv_handles_bom_and_rejects_bad_headers_unknown_and_duplicates(
    tmp_path: Path,
) -> None:
    from voice_train.contracts import write_utterances_jsonl

    records = _make_records(2)
    manifest = tmp_path / "manifest_raw.jsonl"
    write_utterances_jsonl(records, manifest)

    # UTF-8 with BOM (Excel / Google Sheets export)
    bom_csv = tmp_path / "bom.csv"
    with bom_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REVIEW_CSV_COLUMNS))
        writer.writeheader()
        writer.writerow(
            {
                "utterance_id": "u0",
                "session_id": "sess_1",
                "wav_path": "/clips/u0.wav",
                "duration_s": "2.000",
                "pre_transcript": "one",
                "corrected_text": "One edited",
                "drop": "0",
                "notes": "",
            }
        )
        writer.writerow(
            {
                "utterance_id": "u1",
                "session_id": "sess_1",
                "wav_path": "/clips/u1.wav",
                "duration_s": "2.000",
                "pre_transcript": "two",
                "corrected_text": "",
                "drop": "0",
                "notes": "",
            }
        )
    reviewed = ingest_reviewed_csv(manifest, bom_csv, tmp_path / "out_bom.jsonl")
    assert [r.utterance_id for r in reviewed] == ["u0", "u1"]
    assert reviewed[0].reference_text == "One edited"

    # Malformed header
    bad_header = tmp_path / "bad_header.csv"
    bad_header.write_text("id,text\nu0,hello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        ingest_reviewed_csv(manifest, bad_header, tmp_path / "out1.jsonl")

    # Unknown utterance_id
    unknown_csv = tmp_path / "unknown.csv"
    _write_csv(
        unknown_csv,
        [
            {
                "utterance_id": "does_not_exist",
                "session_id": "sess_1",
                "wav_path": "",
                "duration_s": "2.0",
                "pre_transcript": "hi",
                "corrected_text": "",
                "drop": "0",
                "notes": "",
            }
        ],
    )
    with pytest.raises(ValueError, match="unknown utterance_id"):
        ingest_reviewed_csv(manifest, unknown_csv, tmp_path / "out2.jsonl")

    # Duplicate utterance_id
    dup_csv = tmp_path / "dup.csv"
    row = {
        "utterance_id": "u0",
        "session_id": "sess_1",
        "wav_path": "/clips/u0.wav",
        "duration_s": "2.0",
        "pre_transcript": "one",
        "corrected_text": "",
        "drop": "0",
        "notes": "",
    }
    _write_csv(dup_csv, [row, row])
    with pytest.raises(ValueError, match="duplicates utterance_id"):
        ingest_reviewed_csv(manifest, dup_csv, tmp_path / "out3.jsonl")


def test_split_sessions_honors_zero_ratio(multi_session_utterances) -> None:
    splits = split_sessions(
        multi_session_utterances,
        train_ratio=0.75,
        val_ratio=0.25,
        test_ratio=0.0,
        seed=42,
    )
    assert len(splits["test"]) == 0
    assert len(splits["train"]) > len(splits["val"]) > 0


def test_leakage_catches_short_phrase_jaccard() -> None:
    splits = {
        "train": [_rec("t1", "sess_a", "/a.wav", "open the door")],
        "val": [_rec("v1", "sess_b", "/b.wav", "please open the door")],
        "test": [],
    }
    with pytest.raises(SplitLeakageError, match="Jaccard"):
        assert_no_split_leakage(splits)


def test_normalize_rejects_nan_audio(tmp_path: Path) -> None:
    import numpy as np

    bad = tmp_path / "nan.wav"
    samples = np.zeros(16000, dtype=np.float32)
    samples[10] = np.nan
    sf.write(str(bad), samples, 16000, subtype="FLOAT")
    with pytest.raises(ValueError, match="non-finite"):
        normalize_audio_to_wav16k(bad, tmp_path / "out.wav")


def test_same_session_stem_collision_with_numeric_suffix_allocates_unique_ids(
    tmp_path: Path, synthetic_wav_factory
) -> None:
    raw = tmp_path / "raw" / "session_01"
    raw.mkdir(parents=True)
    w = synthetic_wav_factory("src.wav", segments=[(0.4, 2.2)], total_duration_s=3.0, seed=41)
    data, sr = sf.read(str(w), dtype="float32")
    sf.write(str(raw / "take.flac"), data, sr)
    sf.write(str(raw / "take.wav"), data, sr, subtype="PCM_16")
    sf.write(str(raw / "take_1.wav"), data, sr, subtype="PCM_16")

    work = tmp_path / "work"
    assert main(
        [
            "prepare",
            "--input-dir",
            str(tmp_path / "raw"),
            "--work-dir",
            str(work),
            "--vad-backend",
            "energy",
        ]
    ) == 0
    from voice_train.contracts import read_utterances_jsonl

    recs = read_utterances_jsonl(work / "manifest_raw.jsonl")
    assert len(recs) == 3
    assert len({r.utterance_id for r in recs}) == 3
    assert len({r.wav_path for r in recs}) == 3
    assert len(list((work / "normalized" / "session_01").glob("*.wav"))) == 3


def test_fractional_duration_bounds_are_strictly_honored(
    tmp_path: Path, synthetic_wav_factory
) -> None:
    wav = synthetic_wav_factory(
        "frac.wav", segments=[(0.0, 50.0)], total_duration_s=50.0, amplitude=0.25, seed=42
    )
    recs = slice_audio_vad(
        wav,
        tmp_path / "frac_min",
        "s_min",
        min_speech_s=20.00002,
        max_speech_s=28.0,
        target_chunk_s=28.0,
        vad_backend="energy",
    )
    assert recs
    assert all(20.00002 <= r.duration_s <= 28.0 for r in recs)

    wav2 = synthetic_wav_factory(
        "frac2.wav", segments=[(0.0, 6.0)], total_duration_s=6.0, amplitude=0.25, seed=43
    )
    recs2 = slice_audio_vad(
        wav2,
        tmp_path / "frac_max",
        "s_max",
        min_speech_s=1.0,
        max_speech_s=2.00004,
        target_chunk_s=2.0,
        vad_backend="energy",
    )
    assert recs2
    assert all(1.0 <= r.duration_s <= 2.00004 for r in recs2)
