"""Tests for ASR metrics, Hex replacement port, error classification and Go/No-Go gate."""

from __future__ import annotations

import json

import jiwer
import pytest

from voice_train.baseline import (
    COMMON_WORDS,
    apply_hex_replacements,
    classify_baseline_errors,
    evaluate_baseline,
    run_zero_shot_baseline,
)
from voice_train.contracts import UtteranceRecord, write_utterances_jsonl
from voice_train.metrics import bootstrap_wer_delta_ci, compute_asr_metrics


def _records(references: list[str]) -> list[UtteranceRecord]:
    return [
        UtteranceRecord(
            utterance_id=f"u{i:02d}",
            session_id="sess_a",
            source_audio="raw.wav",
            wav_path=f"clip_{i}.wav",
            start_s=0.0,
            end_s=2.0,
            duration_s=2.0,
            reference_text=ref,
        )
        for i, ref in enumerate(references)
    ]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def test_raw_vs_normalized_wer_cer_and_counts():
    refs = ["Hello, world!", "the quick brown fox"]
    hyps = ["hello world", "the quick fox"]
    m = compute_asr_metrics(refs, hyps)

    # Raw text differs (case/punctuation), normalized text is clean for the first utterance.
    assert m["raw_wer"] > m["normalized_wer"]
    assert m["raw_cer"] > m["normalized_cer"] > 0.0

    expected = jiwer.process_words(
        ["hello world", "the quick brown fox"], ["hello world", "the quick fox"]
    )
    assert m["substitutions"] == expected.substitutions
    assert m["deletions"] == expected.deletions
    assert m["insertions"] == expected.insertions
    assert m["hits"] == expected.hits
    assert m["ref_words"] == 6
    assert m["normalized_wer"] == pytest.approx(expected.wer)
    assert m["mer"] == pytest.approx(expected.mer)
    assert m["wil"] == pytest.approx(expected.wil)


def test_exact_substitution_insertion_breakdown():
    m = compute_asr_metrics(["a b c d"], ["a x c d e"])
    assert m["substitutions"] == 1
    assert m["insertions"] == 1
    assert m["deletions"] == 0
    assert m["hits"] == 3
    assert m["normalized_wer"] == pytest.approx(2 / 4)

    m2 = compute_asr_metrics(["a b c d"], ["a b"])
    assert m2["deletions"] == 2
    assert m2["normalized_wer"] == pytest.approx(2 / 4)


def test_alignment_span_operations_are_extracted():
    m = compute_asr_metrics(["alpha beta gamma delta"], ["alpha gamma delta extra"])
    ops = m["alignments"][0]
    types = [op["type"] for op in ops]
    assert "equal" in types
    assert any(op["type"] in ("delete", "insert", "substitute") for op in ops)
    ref_tokens = m["normalized_references"][0]
    hyp_tokens = m["normalized_hypotheses"][0]
    for op in ops:
        assert op["ref_tokens"] == ref_tokens[op["ref_start_idx"] : op["ref_end_idx"]]
        assert op["hyp_tokens"] == hyp_tokens[op["hyp_start_idx"] : op["hyp_end_idx"]]


def test_empty_hypothesis_and_punctuation_only_edge_cases():
    m = compute_asr_metrics(["Hello!", "???"], ["", "..."])
    assert m["num_utterances"] == 2
    assert m["normalized_wer"] >= 0.0
    assert m["raw_wer"] >= 0.0
    # Punctuation-only strings normalize to empty on both sides -> no normalized error.
    assert m["per_utterance"][1]["normalized_wer"] == pytest.approx(0.0)


def test_input_validation():
    with pytest.raises(ValueError):
        compute_asr_metrics([], [])
    with pytest.raises(ValueError):
        compute_asr_metrics(["a"], ["a", "b"])
    with pytest.raises(TypeError):
        compute_asr_metrics(["a"], [1])  # type: ignore[list-item]


def test_bootstrap_wer_delta_ci_deterministic_and_positive_sign():
    refs = ["the quick brown fox jumps over the lazy dog"] * 12
    stock = ["the quick brown fox jumps over a lazy dog"] * 12  # one error each
    ft = ["the quick brown fox jumps over the lazy dog"] * 12  # perfect

    first = bootstrap_wer_delta_ci(refs, stock, ft, n_resamples=300, seed=7)
    second = bootstrap_wer_delta_ci(refs, stock, ft, n_resamples=300, seed=7)
    assert first == second
    assert first["n_utterances"] == 12
    assert first["delta_mean"] > 0
    assert first["prob_improved"] > 0.9
    assert first["ci_low"] <= first["delta_mean"] <= first["ci_high"]

    reversed_sign = bootstrap_wer_delta_ci(refs, ft, stock, n_resamples=300, seed=7)
    assert reversed_sign["delta_mean"] == pytest.approx(-first["delta_mean"])


# ---------------------------------------------------------------------------
# Hex ReplacementSet port
# ---------------------------------------------------------------------------


def test_apply_hex_replacements_case_insensitive():
    assert apply_hex_replacements("Read the file", [{"from": "read", "to": "red"}]) == (
        "red the file"
    )


def test_apply_hex_replacements_literal_metacharacters():
    rules = [{"from": "C++", "to": "cpp"}, {"from": "v2.0", "to": "version two"}]
    assert apply_hex_replacements("I use C++ v2.0 daily", rules) == "I use cpp version two daily"
    # A literal dot must not behave like a regex wildcard.
    assert apply_hex_replacements("v2x0", rules) == "v2x0"


def test_apply_hex_replacements_whole_word_boundaries():
    rules = [{"from": "go", "to": "GO"}, {"from": "data", "to": "DATA"}]
    assert apply_hex_replacements("I go to Google", rules) == "I GO to Google"
    assert apply_hex_replacements("metadata and data", rules) == "metadata and DATA"
    assert apply_hex_replacements("going home", rules) == "going home"


def test_apply_hex_replacements_longest_match_first():
    rules = [{"from": "new", "to": "fresh"}, {"from": "new york", "to": "NYC"}]
    assert apply_hex_replacements("new york city", rules) == "NYC city"


def test_apply_hex_replacements_protected_terms_win_ties():
    rules = [{"from": "read", "to": "red"}]
    assert apply_hex_replacements("please read this", rules, protected_terms=["read"]) == (
        "please read this"
    )
    # Protection only wins ties: a longer replacement still applies.
    rules2 = [{"from": "new york", "to": "NYC"}]
    assert apply_hex_replacements("new york", rules2, protected_terms=["york"]) == "NYC"


def test_common_words_lexicon_is_large_enough():
    assert len(COMMON_WORDS) >= 500
    for word in ("the", "read", "go", "in", "data"):
        assert word in COMMON_WORDS


# ---------------------------------------------------------------------------
# classify_baseline_errors / evaluate_baseline
# ---------------------------------------------------------------------------


def test_classify_oov_proper_noun_creates_low_collision_candidate():
    refs = ["Deploy the Kubernetes cluster to production"] * 10
    hyps = ["Deploy the cooper netties cluster to production"] * 10
    classified, candidates = classify_baseline_errors(refs, hyps)

    oov = [c for c in classified if c.category == "oov_replacement_candidate"]
    assert oov
    top = max(oov, key=lambda c: c.count)
    assert top.ref_phrase == "Kubernetes"
    assert top.hyp_phrase == "cooper netties"
    assert top.collision_risk == "low"
    assert top.safe_for_hex_replacement is True
    assert {"from": "cooper netties", "to": "Kubernetes"} in [
        {"from": c["from"], "to": c["to"]} for c in candidates
    ]


def test_classify_marks_punctuation_casing_only():
    classified, candidates = classify_baseline_errors(["Hello, world!"], ["hello world"])
    assert any(c.category == "punctuation_casing_only" for c in classified)
    assert candidates == []


def test_high_collision_common_word_is_never_a_candidate():
    refs = ["Deploy the Kubernetes cluster to production"] * 10
    hyps = ["Deploy the data cluster to production"] * 10
    classified, candidates = classify_baseline_errors(refs, hyps)
    for cand in candidates:
        assert cand["from"] not in COMMON_WORDS
    high = [c for c in classified if c.collision_risk == "high"]
    assert high
    assert all(not c.safe_for_hex_replacement for c in high)


def test_evaluate_baseline_oov_scenario_tries_hex_first():
    refs = ["Deploy the Kubernetes cluster to production"] * 10
    hyps = ["Deploy the cooper netties cluster to production"] * 10
    report = evaluate_baseline(_records(refs), hyps)
    assert report.recommendation == "TRY_HEX_REPLACEMENTS_FIRST"
    assert report.estimated_wer_after_hex_replacements < 0.035
    assert report.wer_reduction_from_hex_replacements > 0
    assert report.hex_replacement_candidates
    assert report.per_utterance[0]["hyp_after_replacements"] == (
        "Deploy the Kubernetes cluster to production"
    )


def test_evaluate_baseline_heavy_acoustic_scenario_goes_finetune():
    refs = ["we should read the data file now"] * 10
    hyps = ["we should red a date file now"] * 10
    report = evaluate_baseline(_records(refs), hyps)
    assert report.recommendation == "GO_FINETUNE"
    assert report.normalized_wer >= 0.05
    sources = {c["from"] for c in report.hex_replacement_candidates}
    # High-collision common words must never become literal replacements.
    assert not (sources & {"a", "red", "date"})
    assert report.category_counts.get("acoustic_accent_miss", 0) > 0


def test_evaluate_baseline_insufficient_data():
    refs = ["hello there"] * 2
    hyps = ["hello there"] * 2
    report = evaluate_baseline(_records(refs), hyps, min_utterances=10)
    assert report.recommendation == "INSUFFICIENT_DATA"
    assert "at least 10" in report.rationale


def test_run_zero_shot_baseline_writes_artifacts(tmp_path):
    refs = ["deploy the service", "restart the daemon", "check the logs"]
    records = _records(refs)
    manifest = tmp_path / "eval.jsonl"
    write_utterances_jsonl(records, manifest)
    out_dir = tmp_path / "out"

    report = run_zero_shot_baseline(
        manifest,
        out_dir,
        transcriber=lambda rec: rec.reference_text,
        min_utterances=1,
    )
    assert report.normalized_wer == pytest.approx(0.0)
    assert (out_dir / "baseline_report.json").exists()
    assert (out_dir / "baseline_report.md").exists()
    candidates = json.loads((out_dir / "hex_word_replacements_candidates.json").read_text())
    assert isinstance(candidates, list)


# ---------------------------------------------------------------------------
# Regression tests for Phase 1 supervisor audit findings
# ---------------------------------------------------------------------------


def test_raw_cer_preserves_internal_whitespace():
    m = compute_asr_metrics(["hello  world"], ["hello world"])
    assert m["raw_cer"] == pytest.approx(1 / 12)
    assert m["normalized_cer"] == pytest.approx(0.0)


def test_bootstrap_matches_corpus_wer_with_unequal_lengths():
    refs = ["a b", "c d e f g h i j k l m n o p q r s t"]  # 2 words vs 18 words
    stock = ["x y", "c d e f g h i j k l m n o p q r s t"]  # 2 errors / 20 = 0.10
    ft = ["a b", "x x x x g h i j k l m n o p q r s t"]  # 4 errors / 20 = 0.20 (worse!)
    corpus_stock = compute_asr_metrics(refs, stock)["normalized_wer"]
    corpus_ft = compute_asr_metrics(refs, ft)["normalized_wer"]
    expected_delta = corpus_stock - corpus_ft  # -0.10 (fine-tuned is worse!)

    ci = bootstrap_wer_delta_ci(refs, stock, ft, n_resamples=300, seed=42)
    assert ci["delta_mean"] == pytest.approx(expected_delta)
    assert ci["delta_mean"] < 0.0


def test_hex_replacement_port_matches_upstream_rust_edge_cases():
    # Overlapping boundary match resumes 1 char later
    assert apply_hex_replacements("Hi I I think so.", [{"from": "I I", "to": "I"}]) == (
        "Hi I think so."
    )
    # Unspaced script (Han) boundaries allow matching embedded Latin terms
    assert apply_hex_replacements("这个issue很重要", [{"from": "issue", "to": "Issue"}]) == (
        "这个Issue很重要"
    )
    # Empty replacement deletion at sentence start trims punctuation/spaces and capitalizes next
    assert apply_hex_replacements("Um, the build passed.", [{"from": "Um", "to": ""}]) == (
        "The build passed."
    )
    # Configured phrase trimming + UTF-8 byte-length tie-break
    assert apply_hex_replacements("über foo", [{"from": "  über  ", "to": "UEBER"}]) == (
        "UEBER foo"
    )
    # UTF-8 byte length beats char count: "ü" (2 bytes) vs "a" (1 byte)
    assert apply_hex_replacements("ü", [{"from": "ü", "to": "U"}]) == "U"


def test_collision_guards_honor_custom_common_words_ambiguity_and_correct_usage():
    # custom_common_words must block "nettles"
    refs = ["Deploy Kubernetes now"] * 4
    hyps = ["Deploy nettles now"] * 4
    classified, candidates = classify_baseline_errors(refs, hyps, custom_common_words=["nettles"])
    assert candidates == []
    assert any(c.collision_risk == "high" and not c.safe_for_hex_replacement for c in classified)

    # Ambiguous source phrase mapping to 2 different targets must not become a candidate
    refs_amb = ["Deploy Kubernetes now", "Run Kubeflow now"]
    hyps_amb = ["Deploy netties now", "Run netties now"]
    _, cands_amb = classify_baseline_errors(refs_amb, hyps_amb)
    assert cands_amb == []

    # Source phrase appearing correctly elsewhere must not become a candidate
    refs_used = ["Deploy Kubernetes now", "Avoid netties in the garden"]
    hyps_used = ["Deploy netties now", "Avoid netties in the garden"]
    _, cands_used = classify_baseline_errors(refs_used, hyps_used)
    assert cands_used == []


def test_hyphenated_original_span_does_not_duplicate_correct_words():
    refs = ["deploy Kubernetes-service"] * 3
    hyps = ["deploy netties service"] * 3
    _, candidates = classify_baseline_errors(refs, hyps)
    assert len(candidates) == 1
    assert candidates[0]["from"] == "netties"
    assert candidates[0]["to"] == "Kubernetes"
    assert apply_hex_replacements(hyps[0], candidates) == "deploy Kubernetes service"


def test_bootstrap_matches_jiwer_on_empty_and_mixed_empty_references():
    # All empty/punctuation-only references with hallucinated insertions
    refs_empty = ["???", "..."]
    stock_empty = ["uh oh", "bad"]
    ft_empty = ["", ""]
    expected_empty = (
        compute_asr_metrics(refs_empty, stock_empty)["normalized_wer"]
        - compute_asr_metrics(refs_empty, ft_empty)["normalized_wer"]
    )
    ci_empty = bootstrap_wer_delta_ci(refs_empty, stock_empty, ft_empty, n_resamples=300, seed=7)
    assert expected_empty == pytest.approx(3.0)
    assert ci_empty["delta_mean"] == pytest.approx(expected_empty)
    assert ci_empty["prob_improved"] == pytest.approx(1.0)
    assert ci_empty["ci_low"] > 0.0

    # Mixed empty + non-empty references
    refs_mixed = ["???", "hello world"]
    stock_mixed = ["uh oh", "hello world"]
    ft_mixed = ["", "hello world"]
    expected_mixed = (
        compute_asr_metrics(refs_mixed, stock_mixed)["normalized_wer"]
        - compute_asr_metrics(refs_mixed, ft_mixed)["normalized_wer"]
    )
    ci_mixed = bootstrap_wer_delta_ci(refs_mixed, stock_mixed, ft_mixed, n_resamples=500, seed=7)
    assert ci_mixed["delta_mean"] == pytest.approx(expected_mixed)
    assert ci_mixed["prob_improved"] > 0.70
