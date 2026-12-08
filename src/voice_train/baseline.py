"""Zero-shot baseline evaluation, Hex word-replacement simulation, and the Go/No-Go gate.

The :func:`apply_hex_replacements` function is a faithful Python port of Hex's
``ReplacementSet`` (``anomalyco/hex`` ``src/dictation/text_replacements.rs``, audited in Phase 0
§3.4): escaped literal, case-insensitive, Unicode-aware matching with whole-phrase word
boundaries, longest-match-first selection, and protected vocabulary terms that win ties.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from voice_train.contracts import (
    PINNED_BASE_MODEL_ID,
    PINNED_BASE_MODEL_REV,
    BaselineReport,
    ErrorPairClassification,
    UtteranceRecord,
    normalize_transcript_for_eval,
    read_utterances_jsonl,
    save_json,
)
from voice_train.metrics import compute_asr_metrics

__all__ = [
    "COMMON_WORDS",
    "apply_hex_replacements",
    "classify_baseline_errors",
    "evaluate_baseline",
    "main",
    "run_zero_shot_baseline",
]

# ---------------------------------------------------------------------------
# Compact core English lexicon (~600 high-frequency words).
# Bundled so collision-risk scoring never needs an external download.
# ---------------------------------------------------------------------------

_COMMON_WORDS_TEXT = ["a", "about", "above", "after", "again", "against", "all", "almost", "alone", "along", "already", "also", "although", "always", "am", "among", "an", "and", "another", "any", "anyone", "anything", "appear", "appeared", "appears", "are", "area", "around", "as", "ask", "asked", "asking", "asks", "at", "able", "away", "back", "bad", "be", "became", "because", "become", "becomes", "been", "before", "began", "begin", "beginning", "behind", "being", "believe", "believed", "below", "best", "better", "between", "beyond", "big", "both", "bring", "brought", "build", "built", "business", "but", "buy", "by", "call", "called", "calling", "came", "can", "cannot", "car", "care", "case", "certain", "change", "changed", "child", "children", "city", "clear", "close", "come", "comes", "coming", "common", "company", "could", "country", "course", "create", "created", "cut", "data", "day", "deal", "decide", "decided", "did", "die", "different", "do", "does", "doing", "done", "door", "down", "during", "each", "early", "easily", "easy", "education", "end", "enough", "especially", "even", "evening", "ever", "every", "everyone", "everything", "example", "expect", "expected", "eye", "face", "fact", "fall", "family", "far", "father", "feel", "felt", "few", "field", "find", "fine", "first", "five", "follow", "followed", "following", "for", "force", "found", "four", "free", "friend", "from", "front", "full", "game", "gave", "general", "get", "gets", "getting", "girl", "give", "given", "gives", "giving", "go", "goes", "going", "gone", "good", "got", "government", "great", "group", "grow", "had", "half", "hand", "happen", "happened", "happens", "hard", "has", "have", "having", "he", "head", "health", "hear", "heard", "help", "helped", "her", "here", "herself", "high", "him", "himself", "his", "history", "hold", "home", "hope", "hour", "house", "how", "however", "huge", "human", "hundred", "i", "idea", "if", "important", "in", "include", "included", "including", "information", "inside", "instead", "into", "is", "issue", "it", "its", "itself", "job", "just", "keep", "kept", "kid", "kind", "know", "known", "knows", "land", "language", "large", "last", "late", "later", "law", "lead", "learn", "least", "leave", "led", "left", "less", "let", "level", "life", "light", "like", "line", "little", "live", "local", "long", "look", "looked", "looking", "lose", "lost", "lot", "love", "low", "made", "main", "make", "makes", "making", "man", "many", "may", "maybe", "me", "mean", "means", "meant", "meet", "member", "men", "might", "mind", "minute", "miss", "moment", "money", "month", "more", "morning", "most", "mother", "move", "much", "must", "my", "myself", "name", "near", "need", "needed", "needs", "never", "new", "next", "nice", "night", "no", "none", "nor", "not", "note", "nothing", "now", "number", "of", "off", "office", "often", "oh", "old", "on", "once", "one", "only", "open", "or", "order", "other", "others", "our", "out", "over", "own", "part", "people", "perhaps", "person", "place", "plan", "play", "point", "possible", "power", "problem", "program", "provide", "public", "pull", "put", "question", "quite", "raise", "rather", "reach", "read", "ready", "real", "really", "reason", "remember", "report", "require", "required", "research", "rest", "result", "return", "right", "room", "run", "said", "same", "sat", "save", "saw", "say", "says", "school", "second", "see", "seem", "seemed", "seen", "self", "sell", "send", "sense", "sent", "serve", "service", "set", "several", "shall", "she", "short", "should", "show", "showed", "side", "since", "sing", "sit", "small", "so", "social", "some", "something", "sometimes", "son", "song", "soon", "sound", "speak", "special", "stand", "start", "state", "stay", "step", "still", "stop", "story", "strong", "student", "study", "such", "sure", "system", "take", "taken", "talk", "teacher", "team", "tell", "ten", "test", "than", "thank", "that", "the", "their", "them", "themselves", "then", "there", "these", "they", "thing", "think", "third", "this", "those", "though", "thought", "three", "through", "thus", "time", "to", "today", "together", "told", "too", "took", "top", "toward", "town", "try", "turn", "turned", "two", "under", "until", "up", "upon", "us", "use", "used", "uses", "using", "usually", "value", "very", "visit", "voice", "wait", "want", "wanted", "war", "was", "watch", "water", "way", "we", "week", "well", "went", "were", "what", "when", "where", "whether", "which", "while", "white", "who", "whole", "whom", "whose", "why", "wide", "wife", "will", "win", "wind", "window", "wish", "with", "within", "without", "woman", "women", "wonder", "word", "work", "world", "worry", "would", "write", "written", "wrong", "year", "yes", "yet", "you", "young", "your", "yourself"]

COMMON_WORDS: frozenset[str] = frozenset(_COMMON_WORDS_TEXT)


# ---------------------------------------------------------------------------
# Exact Python port of Hex `ReplacementSet` (src/dictation/text_replacements.rs)
# ---------------------------------------------------------------------------

_HORIZONTAL_WS = " \t"
_CLAUSE_PUNCT = ".!?,;:"
_SENTENCE_ENDINGS = (".", "!", "?", "\n")


def _is_unspaced_script(ch: str) -> bool:
    """Match Hex's unspaced-script Unicode set (Han/Kana/Hangul/Thai/Lao/Khmer/Myanmar/Tibetan)."""
    cp = ord(ch)
    return (
        (0x0E00 <= cp <= 0x0E7F)  # Thai
        or (0x0E80 <= cp <= 0x0EFF)  # Lao
        or (0x0F00 <= cp <= 0x0FFF)  # Tibetan
        or (0x1000 <= cp <= 0x109F)  # Myanmar
        or (0x1100 <= cp <= 0x11FF)  # Hangul Jamo
        or (0x1780 <= cp <= 0x17FF)  # Khmer
        or (0x19E0 <= cp <= 0x19FF)  # Khmer Symbols
        or (0x2E80 <= cp <= 0x2FDF)  # CJK Radicals
        or cp in (0x3005, 0x3007)
        or (0x3021 <= cp <= 0x3029)
        or (0x3038 <= cp <= 0x303B)
        or (0x3040 <= cp <= 0x30FF)  # Hiragana + Katakana
        or (0x3130 <= cp <= 0x318F)  # Hangul Compatibility Jamo
        or (0x31F0 <= cp <= 0x31FF)  # Katakana Phonetic Extensions
        or (0x3400 <= cp <= 0x4DBF)  # CJK Extension A
        or (0x4E00 <= cp <= 0x9FFF)  # CJK Unified Ideographs
        or (0xA960 <= cp <= 0xA97F)  # Hangul Jamo Extended-A
        or (0xA9E0 <= cp <= 0xA9FF)  # Myanmar Extended-B
        or (0xAA60 <= cp <= 0xAA7F)  # Myanmar Extended-A
        or (0xAC00 <= cp <= 0xD7FF)  # Hangul Syllables + Extended-B
        or (0xF900 <= cp <= 0xFAFF)  # CJK Compatibility Ideographs
        or (0xFF66 <= cp <= 0xFFDC)  # Halfwidth Katakana + Hangul
        or (0x1B000 <= cp <= 0x1B167)  # Kana Supplement / Extended
        or (0x20000 <= cp <= 0x2FA1F)  # CJK Extensions B..F + Compat
        or (0x30000 <= cp <= 0x323AF)  # CJK Extensions G..I
    )


def _is_word_char(ch: str) -> bool:
    """Hex `word_character`: space-delimited script AND (alphanumeric or underscore)."""
    return (not _is_unspaced_script(ch)) and (ch == "_" or ch.isalnum())


def _has_phrase_boundary(text: str, start: int, end: int) -> bool:
    if start > 0 and _is_word_char(text[start - 1]):
        return False
    return not (end < len(text) and _is_word_char(text[end]))


def _phrase_matches(regex: re.Pattern[str], text: str) -> list[tuple[int, int]]:
    """Mirror Rust `phrase_matches`: rejected boundary resumes one char later."""
    matches: list[tuple[int, int]] = []
    pos = 0
    n = len(text)
    while pos <= n:
        matched = regex.search(text, pos)
        if matched is None:
            break
        start, end = matched.start(), matched.end()
        if start < end and _has_phrase_boundary(text, start, end):
            matches.append((start, end))
            pos = end
        else:
            pos = start + 1
    return matches


def _at_sentence_start(output: str) -> bool:
    trimmed = output.rstrip(_HORIZONTAL_WS)
    return not trimmed or trimmed.endswith(_SENTENCE_ENDINGS)


def _push_segment(output: str, segment: str, capitalize_next: bool) -> tuple[str, bool]:
    if not capitalize_next or not segment:
        out = output + segment
        if any(not ch.isspace() for ch in segment):
            capitalize_next = False
        return out, capitalize_next

    for idx, ch in enumerate(segment):
        if not ch.isspace():
            prefix = output + segment[:idx]
            if ch.islower() and _at_sentence_start(prefix):
                out = prefix + ch.upper() + segment[idx + 1 :]
            else:
                out = prefix + ch + segment[idx + 1 :]
            return out, False
    return output + segment, capitalize_next


def _rule_pattern(rule: dict[str, str]) -> str:
    pattern = rule.get("from") or rule.get("pattern") or ""
    return pattern.strip()


def _rule_replacement(rule: dict[str, str]) -> str:
    if "to" in rule:
        return rule["to"]
    return rule.get("replacement", "")


def apply_hex_replacements(
    text: str,
    rules: list[dict[str, str]],
    protected_terms: list[str] | None = None,
) -> str:
    """Apply Hex-style literal word replacements faithful to ``text_replacements.rs``.

    Matches escaped literal phrases case-insensitively with Unicode semantics and unspaced-script
    boundaries, resumes one char later on rejected boundaries, prioritizes by UTF-8 byte length
    descending -> earliest start -> rule order (with protection rules first so they win ties),
    and mirrors Hex's empty-replacement deletion/capitalization cleanup.
    """
    if not text or (not rules and not protected_terms):
        return text

    # (regex, replacement, is_protection) — protection rules precede replacements to win ties.
    compiled: list[tuple[re.Pattern[str], str, bool]] = []
    for term in protected_terms or []:
        trimmed = term.strip()
        if not trimmed:
            continue
        compiled.append(
            (re.compile(re.escape(trimmed), re.IGNORECASE | re.UNICODE), "", True)
        )
    for rule in rules:
        phrase = _rule_pattern(rule)
        if not phrase:
            continue
        compiled.append(
            (
                re.compile(re.escape(phrase), re.IGNORECASE | re.UNICODE),
                _rule_replacement(rule),
                False,
            )
        )

    # (start, end, rule_index, byte_len)
    candidates: list[tuple[int, int, int, int]] = []
    for rule_idx, (regex, _replacement, _is_protection) in enumerate(compiled):
        for start, end in _phrase_matches(regex, text):
            byte_len = len(text[start:end].encode("utf-8"))
            candidates.append((start, end, rule_idx, byte_len))

    # Longest UTF-8 byte length first, then earliest start, then rule index (protection first).
    candidates.sort(key=lambda c: (-c[3], c[0], c[2]))

    selected: list[tuple[int, int, int]] = []
    for start, end, rule_idx, _byte_len in candidates:
        if any(start < s_end and s_start < end for s_start, s_end, _ in selected):
            continue
        selected.append((start, end, rule_idx))

    if not selected:
        return text

    selected.sort(key=lambda s: s[0])
    output = ""
    cursor = 0
    capitalize_next = False
    for index, (start, end, rule_idx) in enumerate(selected):
        if cursor < start:
            output, capitalize_next = _push_segment(output, text[cursor:start], capitalize_next)
        _regex, replacement, is_protection = compiled[rule_idx]
        if is_protection:
            output += text[start:end]
            capitalize_next = False
            cursor = end
            continue
        if replacement:
            output, capitalize_next = _push_segment(output, replacement, capitalize_next)
            cursor = end
            continue

        # Deletion rule (empty replacement): exact mirror of text_replacements.rs:115-157
        next_limit = selected[index + 1][0] if index + 1 < len(selected) else len(text)
        between = text[end:next_limit]
        if _at_sentence_start(output):
            first_alpha = next((ch for ch in text[start:end] if ch.isalpha()), None)
            if first_alpha is not None and first_alpha.isupper():
                capitalize_next = True
            after_punct = between.lstrip(_CLAUSE_PUNCT)
            after_spaces = after_punct.lstrip(_HORIZONTAL_WS)
            cursor = end + (len(between) - len(after_spaces))
            if (not after_spaces and next_limit == len(text)) or after_spaces.startswith("\n"):
                output = output.rstrip(_HORIZONTAL_WS)
        else:
            remaining = text[end:].lstrip(_HORIZONTAL_WS)
            if (
                (between and between[0] in _CLAUSE_PUNCT)
                or not remaining
                or remaining.startswith("\n")
            ):
                output = output.rstrip(_HORIZONTAL_WS).removesuffix(",")
                if not remaining or remaining.startswith("\n"):
                    after_spaces = between.lstrip(_HORIZONTAL_WS)
                    cursor = end + (len(between) - len(after_spaces))
                else:
                    cursor = end
            elif output and output[-1] in _HORIZONTAL_WS:
                after_spaces = between.lstrip(_HORIZONTAL_WS)
                cursor = end + (len(between) - len(after_spaces))
            else:
                cursor = end

    if cursor < len(text):
        output, capitalize_next = _push_segment(output, text[cursor:], capitalize_next)
    return output


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------


def _norm_tokens(text: str) -> list[str]:
    return normalize_transcript_for_eval(text).split()


_ORIG_SPLIT_RE = re.compile(r"[\s\-/\u2014\u2013_]+")


def _split_original_subtokens(text: str) -> list[str]:
    """Split text on whitespace and compound separators so hyphenated words map cleanly."""
    parts = [p for p in _ORIG_SPLIT_RE.split(text) if p]
    return parts


def _normalized_tokens_with_origin(text: str) -> tuple[list[str], list[str], list[int]]:
    """Return ``(norm_tokens, original_subtokens, origin_index_per_norm_token)``."""
    norm_tokens = _norm_tokens(text)
    orig_parts = _split_original_subtokens(text)
    origin: list[int] = []
    flat: list[str] = []
    for orig_idx, token in enumerate(orig_parts):
        for norm_token in _norm_tokens(token):
            flat.append(norm_token)
            origin.append(orig_idx)
    if flat == norm_tokens:
        return norm_tokens, orig_parts, origin
    n_orig = max(1, len(orig_parts))
    n_norm = max(1, len(norm_tokens))
    fallback = [min(n_orig - 1, i * n_orig // n_norm) for i in range(len(norm_tokens))]
    return norm_tokens, orig_parts, fallback


def _merge_error_spans(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge adjacent non-equal alignment chunks into contiguous error spans.

    ``jiwer`` may split one perceptual error into e.g. an insertion followed by a
    substitution (``cooper`` + ``netties`` for ``Kubernetes``); merging keeps phrase-level
    replacement candidates coherent.
    """
    merged: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for op in ops:
        if op["type"] == "equal":
            if current is not None:
                merged.append(current)
                current = None
            continue
        if current is None:
            current = {
                "ref_start_idx": op["ref_start_idx"],
                "ref_end_idx": op["ref_end_idx"],
                "hyp_start_idx": op["hyp_start_idx"],
                "hyp_end_idx": op["hyp_end_idx"],
            }
        else:
            current["ref_end_idx"] = op["ref_end_idx"]
            current["hyp_end_idx"] = op["hyp_end_idx"]
    if current is not None:
        merged.append(current)
    return merged


def _original_phrase(original_tokens: list[str], origin: list[int], start: int, end: int) -> str:
    if start >= end or not original_tokens:
        return ""
    first = origin[start]
    last = origin[end - 1]
    return " ".join(original_tokens[first : last + 1])


def _is_acronym(token: str) -> bool:
    letters = [c for c in token if c.isalpha()]
    return len(letters) >= 2 and all(c.isupper() for c in letters)


def _is_camel_case(token: str) -> bool:
    return any(c.isupper() for c in token[1:]) and any(c.islower() for c in token)


def _is_technical_ref(
    ref_phrase: str,
    ref_tokens: list[str],
    common_words: frozenset[str] = COMMON_WORDS,
) -> bool:
    raw_tokens = ref_phrase.split()
    if any(_is_acronym(t) for t in raw_tokens):
        return True
    if any(_is_camel_case(t) for t in raw_tokens):
        return True
    if any(any(c.isdigit() for c in t) for t in raw_tokens):
        return True
    return any(t not in common_words for t in ref_tokens)


def _collision_for_hypothesis(
    hyp_phrase: str,
    count: int,
    common_words: frozenset[str] = COMMON_WORDS,
) -> tuple[str, bool, str]:
    tokens = _norm_tokens(hyp_phrase)
    if not tokens:
        return "high", False, "hypothesis span is empty; nothing to replace safely"
    if len(tokens) == 1 and tokens[0] in common_words:
        return (
            "high",
            False,
            f"single high-frequency English word {tokens[0]!r} would corrupt ordinary dictation",
        )
    if all(t in common_words for t in tokens):
        return (
            "medium",
            False,
            "multi-word phrase made entirely of common English words is ambiguous",
        )
    if len(tokens) == 1:
        token = tokens[0]
        if len(token) >= 4 or count >= 2:
            return "low", True, f"distinctive non-dictionary token {token!r} is unlikely in normal speech"
        return "medium", False, f"short rare token {token!r} may collide with ordinary words"
    return "low", True, "multi-word non-generic phrase is distinctive and safe to replace"


def classify_baseline_errors(
    references: list[str],
    hypotheses: list[str],
    *,
    custom_common_words: list[str] | None = None,
) -> tuple[list[ErrorPairClassification], list[dict[str, str]]]:
    """Classify baseline errors and produce safe Hex replacement candidates.

    Returns ``(classified_errors, hex_replacement_candidates)`` where each candidate is
    ``{"from": hyp_phrase, "to": ref_phrase, "rationale": ...}`` and only includes rules whose
    collision risk is low enough to be safe for literal Hex replacement.
    """
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")
    if not references:
        raise ValueError("references must be non-empty")

    common = COMMON_WORDS
    if custom_common_words:
        common = frozenset(set(COMMON_WORDS) | {w.casefold() for w in custom_common_words})

    def is_common(token: str) -> bool:
        return token in common

    metrics = compute_asr_metrics(references, hypotheses)
    alignments = metrics["alignments"]
    norm_refs = metrics["normalized_references"]

    grouped: dict[tuple[str, str, str], int] = {}
    equal_spans_text: list[str] = []
    targets_by_hyp_norm: dict[str, set[str]] = {}

    for idx, (ref, hyp) in enumerate(zip(references, hypotheses, strict=True)):
        raw_ref = ref.strip()
        raw_hyp = hyp.strip()
        norm_ref = normalize_transcript_for_eval(ref)
        norm_hyp = normalize_transcript_for_eval(hyp)

        for op in alignments[idx]:
            if op["type"] == "equal" and op["ref_tokens"]:
                equal_spans_text.append(" ".join(op["ref_tokens"]))

        if raw_ref != raw_hyp and norm_ref == norm_hyp:
            key = ("punctuation_casing_only", raw_ref, raw_hyp)
            grouped[key] = grouped.get(key, 0) + 1
            continue

        _norm_tokens_ref, original_subtokens, origin = _normalized_tokens_with_origin(ref)
        hyp_tokens = metrics["normalized_hypotheses"][idx]

        for op in _merge_error_spans(alignments[idx]):
            ref_start = op["ref_start_idx"]
            ref_end = op["ref_end_idx"]
            hyp_start = op["hyp_start_idx"]
            hyp_end = op["hyp_end_idx"]
            ref_phrase = _original_phrase(original_subtokens, origin, ref_start, ref_end)
            ref_phrase = ref_phrase.strip(".,!?;:\"'()[]{}")
            hyp_phrase = " ".join(hyp_tokens[hyp_start:hyp_end])

            if ref_phrase and hyp_phrase:
                ref_tokens = norm_refs[idx][ref_start:ref_end]
                hyp_norm = normalize_transcript_for_eval(hyp_phrase)
                ref_norm = normalize_transcript_for_eval(ref_phrase)
                targets_by_hyp_norm.setdefault(hyp_norm, set()).add(ref_norm)
                oov_like = _is_technical_ref(ref_phrase, ref_tokens, common) or any(
                    not is_common(t) for t in ref_tokens
                )
                if oov_like:
                    key = ("oov_replacement_candidate", ref_phrase, hyp_phrase)
                else:
                    key = ("acoustic_accent_miss", ref_phrase, hyp_phrase)
            else:  # pure deletion or insertion
                key = ("insertion_deletion", ref_phrase, hyp_phrase)

            grouped[key] = grouped.get(key, 0) + 1

    def _appears_correctly_elsewhere(hyp_phrase: str) -> bool:
        hyp_norm = normalize_transcript_for_eval(hyp_phrase)
        if not hyp_norm:
            return False
        pat = re.compile(rf"(?<!\w){re.escape(hyp_norm)}(?!\w)", re.UNICODE)
        return any(pat.search(span) is not None for span in equal_spans_text)

    classified: list[ErrorPairClassification] = []
    candidates: list[dict[str, str]] = []
    seen_candidates: set[str] = set()

    for (category, ref_phrase, hyp_phrase), count in sorted(
        grouped.items(), key=lambda item: (-item[1], item[0])
    ):
        ref_tokens = _norm_tokens(ref_phrase)
        hyp_tokens = _norm_tokens(hyp_phrase)
        hyp_norm = normalize_transcript_for_eval(hyp_phrase)

        if category == "punctuation_casing_only":
            collision = "low"
            safe = False
            rationale = (
                "raw transcript differs only in punctuation/casing; normalized text is identical"
            )
        elif category == "insertion_deletion":
            collision = "high" if any(is_common(t) for t in (hyp_tokens or ref_tokens)) else "medium"
            safe = False
            rationale = (
                "dropped or inserted words are acoustic/alignment errors, not literal replacements"
            )
        elif category == "acoustic_accent_miss":
            collision = "high" if any(is_common(t) for t in hyp_tokens) else "medium"
            safe = False
            rationale = (
                "reference is common English; this is an inconsistent acoustic/accent confusion "
                "that literal replacement would corrupt"
            )
        else:  # oov_replacement_candidate
            collision, safe, rationale = _collision_for_hypothesis(hyp_phrase, count, common)
            if safe and len(targets_by_hyp_norm.get(hyp_norm, set())) > 1:
                collision = "high"
                safe = False
                rationale = (
                    f"source phrase {hyp_phrase!r} maps to multiple different targets; "
                    "a single literal replacement would corrupt one of them"
                )
            elif safe and _appears_correctly_elsewhere(hyp_phrase):
                collision = "high"
                safe = False
                rationale = (
                    f"source phrase {hyp_phrase!r} also appears correctly in valid speech; "
                    "literal replacement would corrupt legitimate transcripts"
                )

        classified.append(
            ErrorPairClassification(
                ref_phrase=ref_phrase,
                hyp_phrase=hyp_phrase,
                count=count,
                category=category,  # type: ignore[arg-type]
                collision_risk=collision,  # type: ignore[arg-type]
                safe_for_hex_replacement=safe,
                rationale=rationale,
            )
        )

        if safe and hyp_phrase and ref_phrase and hyp_norm not in seen_candidates:
            seen_candidates.add(hyp_norm)
            candidates.append(
                {
                    "from": hyp_phrase,
                    "to": ref_phrase,
                    "rationale": f"{rationale} (observed {count}x)",
                }
            )

    return classified, candidates


# ---------------------------------------------------------------------------
# Baseline evaluation & Go/No-Go gate
# ---------------------------------------------------------------------------


def _acoustic_edit_tokens(classified: list[ErrorPairClassification]) -> int:
    total = 0
    for item in classified:
        if item.category not in ("acoustic_accent_miss", "insertion_deletion"):
            continue
        span = max(len(_norm_tokens(item.ref_phrase)), len(_norm_tokens(item.hyp_phrase)), 1)
        total += item.count * span
    return total


def evaluate_baseline(
    records: list[UtteranceRecord],
    hypotheses: list[str],
    *,
    min_utterances: int = 10,
    go_wer_threshold: float = 0.05,
    residual_acoustic_wer_threshold: float = 0.035,
) -> BaselineReport:
    """Score a zero-shot baseline and decide between Hex replacements and fine-tuning."""
    if len(records) != len(hypotheses):
        raise ValueError(
            f"records and hypotheses must have equal length, got {len(records)} vs {len(hypotheses)}"
        )
    if not records:
        raise ValueError("records must be non-empty")

    references = [rec.reference_text for rec in records]
    metrics = compute_asr_metrics(references, hypotheses)
    classified, candidates = classify_baseline_errors(references, hypotheses)

    rules = [{"from": c["from"], "to": c["to"]} for c in candidates]
    hyp_after = [apply_hex_replacements(h, rules) for h in hypotheses]
    after_metrics = compute_asr_metrics(references, hyp_after)
    estimated_wer_after = float(after_metrics["normalized_wer"])
    wer_reduction = float(metrics["normalized_wer"]) - estimated_wer_after

    ref_words = int(metrics["ref_words"])
    acoustic_wer = min(1.0, _acoustic_edit_tokens(classified) / ref_words) if ref_words else 0.0
    normalized_wer = float(metrics["normalized_wer"])

    if len(records) < min_utterances:
        recommendation = "INSUFFICIENT_DATA"
        rationale = (
            f"Only {len(records)} utterances recorded; need at least {min_utterances} to make a "
            "reliable Go/No-Go decision. Record more dictation before deciding."
        )
    elif estimated_wer_after < residual_acoustic_wer_threshold:
        recommendation = "TRY_HEX_REPLACEMENTS_FIRST"
        rationale = (
            f"Stock normalized WER is {normalized_wer:.4f} and applying the "
            f"{len(candidates)} safe Hex word replacement(s) lowers it to "
            f"{estimated_wer_after:.4f} (< {residual_acoustic_wer_threshold:.4f}). "
            "Configure these literal replacements in Hex before spending A100 time."
        )
    elif normalized_wer >= go_wer_threshold or acoustic_wer >= residual_acoustic_wer_threshold:
        recommendation = "GO_FINETUNE"
        rationale = (
            f"Normalized WER is {normalized_wer:.4f} (threshold {go_wer_threshold:.4f}) with "
            f"~{acoustic_wer:.4f} WER attributable to acoustic/accent and insertion/deletion "
            f"errors (residual threshold {residual_acoustic_wer_threshold:.4f}); safe Hex "
            f"replacements only reach {estimated_wer_after:.4f}. Fine-tuning is justified."
        )
    else:
        recommendation = "TRY_HEX_REPLACEMENTS_FIRST"
        rationale = (
            f"Normalized WER is {normalized_wer:.4f} (< {go_wer_threshold:.4f}) and the residual "
            f"acoustic WER ~{acoustic_wer:.4f} is below {residual_acoustic_wer_threshold:.4f}; "
            f"Hex replacements reach {estimated_wer_after:.4f}. Try Hex replacements first."
        )

    category_counts = Counter[str]()
    for item in classified:
        category_counts[item.category] += item.count

    per_utterance: list[dict[str, Any]] = []
    for rec, hyp, hyp_repl, utt in zip(records, hypotheses, hyp_after, metrics["per_utterance"], strict=True):
        per_utterance.append(
            {
                "utterance_id": rec.utterance_id,
                "session_id": rec.session_id,
                "ref": rec.reference_text,
                "hyp": hyp,
                "hyp_after_replacements": hyp_repl,
                "norm_wer": float(utt["normalized_wer"]),
            }
        )

    return BaselineReport(
        num_utterances=len(records),
        total_duration_s=float(sum(rec.duration_s for rec in records)),
        raw_wer=float(metrics["raw_wer"]),
        raw_cer=float(metrics["raw_cer"]),
        normalized_wer=normalized_wer,
        normalized_cer=float(metrics["normalized_cer"]),
        substitutions=int(metrics["substitutions"]),
        deletions=int(metrics["deletions"]),
        insertions=int(metrics["insertions"]),
        hits=int(metrics["hits"]),
        category_counts=dict(category_counts),
        estimated_wer_after_hex_replacements=estimated_wer_after,
        wer_reduction_from_hex_replacements=wer_reduction,
        hex_replacement_candidates=candidates,
        classified_errors=classified,
        recommendation=recommendation,  # type: ignore[arg-type]
        rationale=rationale,
        per_utterance=per_utterance,
    )


def _render_baseline_markdown(report: BaselineReport) -> str:
    lines = [
        "# Zero-Shot Baseline & Go/No-Go Report",
        "",
        f"- **Recommendation:** `{report.recommendation}`",
        f"- **Rationale:** {report.rationale}",
        f"- **Utterances:** {report.num_utterances} ({report.total_duration_s:.1f}s audio)",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Raw WER | {report.raw_wer:.4f} |",
        f"| Raw CER | {report.raw_cer:.4f} |",
        f"| Normalized WER | {report.normalized_wer:.4f} |",
        f"| Normalized CER | {report.normalized_cer:.4f} |",
        (
            f"| Substitutions / Deletions / Insertions / Hits | "
            f"{report.substitutions} / {report.deletions} / {report.insertions} / {report.hits} |"
        ),
        (
            f"| Estimated WER after Hex replacements | "
            f"{report.estimated_wer_after_hex_replacements:.4f} |"
        ),
        (
            f"| WER reduction from Hex replacements | "
            f"{report.wer_reduction_from_hex_replacements:.4f} |"
        ),
        "",
        "## Error Categories",
        "",
        "| Category | Count |",
        "| --- | --- |",
    ]
    for category, count in sorted(report.category_counts.items()):
        lines.append(f"| {category} | {count} |")
    lines += ["", "## Safe Hex Replacement Candidates", ""]
    if report.hex_replacement_candidates:
        lines += ["| From | To | Rationale |", "| --- | --- | --- |"]
        for cand in report.hex_replacement_candidates:
            lines.append(f"| `{cand['from']}` | `{cand['to']}` | {cand['rationale']} |")
    else:
        lines.append("_None: no low-collision replacement candidates._")
    lines.append("")
    return "\n".join(lines)


def run_zero_shot_baseline(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    model_id: str = PINNED_BASE_MODEL_ID,
    model_rev: str = PINNED_BASE_MODEL_REV,
    language: str = "en",
    transcript_mode: str = "verbatim",
    transcriber: Callable[[UtteranceRecord], str] | None = None,
    min_utterances: int = 10,
) -> BaselineReport:
    """Transcribe a manifest zero-shot, evaluate it, and write report artifacts to ``output_dir``."""
    records = read_utterances_jsonl(manifest_path)
    if not records:
        raise ValueError(f"manifest {manifest_path} contains no utterances")

    if transcriber is None:
        hypotheses = _hf_transcribe_records(
            records,
            model_id=model_id,
            model_rev=model_rev,
            language=language,
            transcript_mode=transcript_mode,
        )
    else:
        hypotheses = [str(transcriber(rec)) for rec in records]

    report = evaluate_baseline(records, hypotheses, min_utterances=min_utterances)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(report, out_dir / "baseline_report.json")
    (out_dir / "baseline_report.md").write_text(
        _render_baseline_markdown(report), encoding="utf-8"
    )
    save_json(report.hex_replacement_candidates, out_dir / "hex_word_replacements_candidates.json")
    return report


def _hf_transcribe_records(
    records: list[UtteranceRecord],
    *,
    model_id: str,
    model_rev: str,
    language: str,
    transcript_mode: str,
) -> list[str]:
    """Lazy HuggingFace Cohere ASR inference (Colab-only dependencies)."""
    try:
        import soundfile as sf
        import torch
        from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
    except ImportError as exc:  # pragma: no cover - exercised only on Colab
        raise ImportError(
            "HuggingFace inference needs `transformers==5.27.0` and `torch`. "
            "Install the Colab extras: `uv pip install -e '.[colab]'`."
        ) from exc

    processor = AutoProcessor.from_pretrained(model_id, revision=model_rev)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        model_id, revision=model_rev, dtype=torch.bfloat16
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    model_dtype = getattr(model, "dtype", None)

    hypotheses: list[str] = []
    for rec in records:
        audio, sample_rate = sf.read(rec.wav_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sample_rate != 16000:
            raise ValueError(f"expected 16 kHz audio for {rec.wav_path}, got {sample_rate}")
        inputs = processor.apply_transcription_request(
            audio=audio,
            language=language,
            transcript_mode=transcript_mode,
            tokenize=True,
            return_tensors="pt",
        )
        audio_chunk_index = inputs.pop("audio_chunk_index", None)
        moved: dict[str, Any] = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                if torch.is_floating_point(v) and model_dtype is not None:
                    moved[k] = v.to(device=device, dtype=model_dtype)
                else:
                    moved[k] = v.to(device=device)
        with torch.no_grad():
            generated = model.generate(**moved)
        if audio_chunk_index is not None:
            decoded = processor.decode(
                generated,
                skip_special_tokens=True,
                audio_chunk_index=audio_chunk_index,
            )
            text = decoded[0] if isinstance(decoded, list) else decoded
        else:
            text = processor.decode(generated[0], skip_special_tokens=True)
        hypotheses.append(str(text).strip())
    return hypotheses


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m voice_train.baseline",
        description="Run a zero-shot ASR baseline and Go/No-Go gate on a manifest.",
    )
    parser.add_argument("--manifest", required=True, help="JSONL manifest of UtteranceRecords")
    parser.add_argument("--output-dir", required=True, help="Directory for report artifacts")
    parser.add_argument("--language", default="en")
    parser.add_argument("--transcript-mode", default="verbatim", choices=["verbatim", "clean"])
    parser.add_argument("--model-id", default=PINNED_BASE_MODEL_ID)
    parser.add_argument("--model-rev", default=PINNED_BASE_MODEL_REV)
    parser.add_argument("--min-utterances", type=int, default=10)
    args = parser.parse_args(argv)

    report = run_zero_shot_baseline(
        args.manifest,
        args.output_dir,
        model_id=args.model_id,
        model_rev=args.model_rev,
        language=args.language,
        transcript_mode=args.transcript_mode,
        min_utterances=args.min_utterances,
    )
    print(
        f"Recommendation: {report.recommendation} | normalized WER "
        f"{report.normalized_wer:.4f} -> {report.estimated_wer_after_hex_replacements:.4f} "
        f"after {len(report.hex_replacement_candidates)} Hex replacement(s)"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
