"""ASR evaluation metrics: raw vs. normalized WER/CER, edit breakdown, alignments, bootstrap CI.

All normalization for evaluation goes through
:func:`voice_train.contracts.normalize_transcript_for_eval` so every stage scores text the
same way. Raw metrics intentionally preserve casing and punctuation to mirror live Hex output.
"""

from __future__ import annotations

from typing import Any

import jiwer
import numpy as np

from voice_train.contracts import normalize_transcript_for_eval

__all__ = [
    "ALIGNMENT_OP_TYPES",
    "bootstrap_wer_delta_ci",
    "compute_asr_metrics",
    "per_utterance_wer",
]

ALIGNMENT_OP_TYPES: tuple[str, ...] = ("equal", "substitute", "delete", "insert")


def _validate_inputs(references: list[str], hypotheses: list[str]) -> None:
    if not isinstance(references, list) or not isinstance(hypotheses, list):
        raise TypeError("references and hypotheses must be lists of strings")
    if len(references) != len(hypotheses):
        raise ValueError(
            f"references and hypotheses must have equal length, got "
            f"{len(references)} vs {len(hypotheses)}"
        )
    if not references:
        raise ValueError("references must be non-empty")
    for i, (ref, hyp) in enumerate(zip(references, hypotheses, strict=True)):
        if not isinstance(ref, str) or not isinstance(hyp, str):
            raise TypeError(f"entry {i} is not a string pair: {ref!r}, {hyp!r}")


def _raw_trim(text: str) -> str:
    """Exact live-output string with ONLY surrounding whitespace trimmed."""
    return text.strip()


def _extract_alignments(word_output: jiwer.WordOutput) -> list[list[dict[str, Any]]]:
    """Span-level word error operations (equal/substitute/delete/insert) per utterance."""
    result: list[list[dict[str, Any]]] = []
    for utt_idx, chunks in enumerate(word_output.alignments):
        ref_tokens = word_output.references[utt_idx]
        hyp_tokens = word_output.hypotheses[utt_idx]
        ops: list[dict[str, Any]] = []
        for chunk in chunks:
            ops.append(
                {
                    "type": chunk.type,
                    "ref_start_idx": chunk.ref_start_idx,
                    "ref_end_idx": chunk.ref_end_idx,
                    "hyp_start_idx": chunk.hyp_start_idx,
                    "hyp_end_idx": chunk.hyp_end_idx,
                    "ref_tokens": list(ref_tokens[chunk.ref_start_idx : chunk.ref_end_idx]),
                    "hyp_tokens": list(hyp_tokens[chunk.hyp_start_idx : chunk.hyp_end_idx]),
                }
            )
        result.append(ops)
    return result


def compute_asr_metrics(references: list[str], hypotheses: list[str]) -> dict[str, Any]:
    """Compute raw and normalized ASR error metrics with an edit breakdown and alignments.

    Raw metrics preserve casing/punctuation (only whitespace-trimmed) to match live Hex output.
    Normalized metrics use :func:`normalize_transcript_for_eval` and ``jiwer.process_words`` /
    ``jiwer.process_characters`` so downstream baseline analysis can operate on exact spans.
    """
    _validate_inputs(references, hypotheses)

    raw_refs = [_raw_trim(r) for r in references]
    raw_hyps = [_raw_trim(h) for h in hypotheses]
    norm_refs = [normalize_transcript_for_eval(r) for r in references]
    norm_hyps = [normalize_transcript_for_eval(h) for h in hypotheses]

    raw_words = jiwer.process_words(raw_refs, raw_hyps)
    raw_chars = jiwer.process_characters(raw_refs, raw_hyps)
    norm_words = jiwer.process_words(norm_refs, norm_hyps)
    norm_chars = jiwer.process_characters(norm_refs, norm_hyps)

    ref_words = int(sum(len(tokens) for tokens in norm_words.references))
    raw_ref_words = int(sum(len(tokens) for tokens in raw_words.references))

    per_utterance: list[dict[str, Any]] = []
    for i in range(len(references)):
        u_raw_w = jiwer.process_words([raw_refs[i]], [raw_hyps[i]])
        u_raw_c = jiwer.process_characters([raw_refs[i]], [raw_hyps[i]])
        u_norm_w = jiwer.process_words([norm_refs[i]], [norm_hyps[i]])
        u_norm_c = jiwer.process_characters([norm_refs[i]], [norm_hyps[i]])
        per_utterance.append(
            {
                "index": i,
                "reference": references[i],
                "hypothesis": hypotheses[i],
                "raw_wer": float(u_raw_w.wer),
                "raw_cer": float(u_raw_c.cer),
                "normalized_wer": float(u_norm_w.wer),
                "normalized_cer": float(u_norm_c.cer),
                "substitutions": int(u_norm_w.substitutions),
                "deletions": int(u_norm_w.deletions),
                "insertions": int(u_norm_w.insertions),
                "hits": int(u_norm_w.hits),
                "ref_words": int(sum(len(t) for t in u_norm_w.references)),
            }
        )

    return {
        "num_utterances": len(references),
        "raw_wer": float(raw_words.wer),
        "raw_cer": float(raw_chars.cer),
        "normalized_wer": float(norm_words.wer),
        "normalized_cer": float(norm_chars.cer),
        "mer": float(norm_words.mer),
        "wil": float(norm_words.wil),
        "substitutions": int(norm_words.substitutions),
        "deletions": int(norm_words.deletions),
        "insertions": int(norm_words.insertions),
        "hits": int(norm_words.hits),
        "ref_words": ref_words,
        "raw_ref_words": raw_ref_words,
        "raw_substitutions": int(raw_words.substitutions),
        "raw_deletions": int(raw_words.deletions),
        "raw_insertions": int(raw_words.insertions),
        "raw_hits": int(raw_words.hits),
        "normalized_references": [list(tokens) for tokens in norm_words.references],
        "normalized_hypotheses": [list(tokens) for tokens in norm_words.hypotheses],
        "alignments": _extract_alignments(norm_words),
        "raw_alignments": _extract_alignments(raw_words),
        "per_utterance": per_utterance,
    }


def per_utterance_wer(reference: str, hypothesis: str) -> float:
    """Utterance-level normalized WER, with a defined value for empty references.

    ``jiwer`` returns a per-corpus WER; for a single empty reference we return ``0.0`` when the
    hypothesis is also empty, otherwise ``1.0`` so a hallucinated insertion is never free.
    """
    ref = normalize_transcript_for_eval(reference)
    hyp = normalize_transcript_for_eval(hypothesis)
    if not ref.split():
        return 0.0 if not hyp.split() else 1.0
    out = jiwer.process_words([ref], [hyp])
    return float(out.wer)


def _utterance_word_edits_and_len(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return ``(word_edits, ref_word_count)`` on normalized text for corpus WER bootstrap."""
    ref = normalize_transcript_for_eval(reference)
    hyp = normalize_transcript_for_eval(hypothesis)
    ref_tokens = ref.split()
    hyp_tokens = hyp.split()
    if not ref_tokens:
        return len(hyp_tokens), 0
    out = jiwer.process_words([ref], [hyp])
    edits = int(out.substitutions + out.deletions + out.insertions)
    return edits, len(ref_tokens)


def bootstrap_wer_delta_ci(
    references: list[str],
    stock_hyps: list[str],
    finetuned_hyps: list[str],
    *,
    n_resamples: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired utterance-level bootstrap CI for corpus ``WER(stock) - WER(finetuned)``.

    Resamples per-utterance edit totals and reference word counts so the bootstrapped statistic
    matches corpus WER rather than unweighted utterance averages. Positive ``delta_mean`` means
    the fine-tuned model is better. Fully deterministic for a fixed ``seed``.
    """
    if len(references) != len(stock_hyps) or len(references) != len(finetuned_hyps):
        raise ValueError("references, stock_hyps and finetuned_hyps must have equal length")
    if not references:
        raise ValueError("references must be non-empty")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must be in (0, 1)")

    stock_edits = np.empty(len(references), dtype=np.float64)
    ft_edits = np.empty(len(references), dtype=np.float64)
    ref_lens = np.empty(len(references), dtype=np.float64)
    for i, (ref, stock, ft) in enumerate(zip(references, stock_hyps, finetuned_hyps, strict=True)):
        s_ed, r_len = _utterance_word_edits_and_len(ref, stock)
        f_ed, _ = _utterance_word_edits_and_len(ref, ft)
        stock_edits[i] = s_ed
        ft_edits[i] = f_ed
        ref_lens[i] = r_len

    total_ref = float(ref_lens.sum())
    corpus_delta = float(
        (stock_edits.sum() - ft_edits.sum()) / (total_ref if total_ref > 0.0 else 1.0)
    )

    n = len(references)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    denom = ref_lens[idx].sum(axis=1)
    numer = stock_edits[idx].sum(axis=1) - ft_edits[idx].sum(axis=1)
    resampled_deltas = numer / np.where(denom > 0.0, denom, 1.0)

    alpha = (1.0 - ci) / 2.0
    ci_low = float(np.quantile(resampled_deltas, alpha))
    ci_high = float(np.quantile(resampled_deltas, 1.0 - alpha))

    return {
        "delta_mean": corpus_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "prob_improved": float(np.mean(resampled_deltas > 0.0)),
        "n_utterances": n,
        "n_resamples": int(n_resamples),
        "ci": float(ci),
        "seed": int(seed),
    }
