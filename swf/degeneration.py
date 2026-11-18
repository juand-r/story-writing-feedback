"""Word-salad ("degenerate text") test, shared by the pipeline (which discards and rewrites a
degenerate editor letter, JD 2026-11-18) and the checker."""

import re

# Degeneration ("word salad"): English prose is ~25-50% short function words in any 200-word
# stretch; random-word output has almost none. Calibrated on canary v1 (2026-11-17): GPT-5.5
# and Opus 5.5 texts never fell below 0.27 (letters lowest, because of headings and quotations);
# Llama-3.1-8B at temperature 1.2 fell to 0.00. Repetition checks do not catch this.
FUNCTION_WORDS = frozenset(
    "the a an of and to in that it is was he she they i you we his her their its on for with as at by "
    "from but not or be have had has this which who what when there were are been would could will "
    "said all one so if into out up then than them him me my your our no just about over only".split()
)
FUNCTION_WORD_WINDOW = 200
FUNCTION_WORD_STEP = 50
DEGENERATE_FUNCTION_WORD_SHARE = 0.15
# Added 2026-11-18 (data validator): salad confined to the last sentence or two is averaged away
# in a 200-word window, so every 50-word stretch is checked too (1-word steps). Calibration on
# 1,270 known-good texts (GPT-5.5, Opus 5.5, canary-v3 letters and texts, recommended-setting
# diagnosis runs, 460 human TMAS texts): lowest 0.10 (a canary-v1 GPT-5.5 letter's list of nouns),
# then 0.16. End-of-text salad in the diagnosis scored 0.00-0.08, with two borderline cases at 0.10.
SHORT_WINDOW = 50
DEGENERATE_SHORT_WINDOW_SHARE = 0.09


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def _min_window_share(words: list[str], window: int, step: int) -> float:
    """Lowest function-word share over windows of `window` words, stepping by `step`; the last
    window always ends at the last word (before 2026-11-18 up to step-1 final words were skipped)."""
    if len(words) <= window:
        return sum(w in FUNCTION_WORDS for w in words) / max(len(words), 1)
    starts = list(range(0, len(words) - window + 1, step))
    if starts[-1] != len(words) - window:
        starts.append(len(words) - window)
    return min(sum(w in FUNCTION_WORDS for w in words[i : i + window]) / window for i in starts)


def min_function_word_share(text: str) -> float:
    """Lowest share of function words over sliding 200-word windows (whole text if shorter)."""
    return _min_window_share(_words(text), FUNCTION_WORD_WINDOW, FUNCTION_WORD_STEP)


def min_short_window_share(text: str) -> float:
    """Lowest share of function words over sliding 50-word windows (catches salad at the very end).
    Texts shorter than 50 words return 1.0 (too short to judge this way)."""
    words = _words(text)
    if len(words) < SHORT_WINDOW:
        return 1.0
    is_function = [w in FUNCTION_WORDS for w in words]
    count = best = sum(is_function[:SHORT_WINDOW])
    for i in range(SHORT_WINDOW, len(words)):  # every 50-word stretch, one word at a time
        count += is_function[i] - is_function[i - SHORT_WINDOW]
        best = min(best, count)
    return best / SHORT_WINDOW


def is_degenerate(text: str) -> bool:
    """True if the text contains word salad: a 200-word stretch under 15% function words, or a
    50-word stretch under 9%."""
    return (
        min_function_word_share(text) < DEGENERATE_FUNCTION_WORD_SHARE
        or min_short_window_share(text) < DEGENERATE_SHORT_WINDOW_SHARE
    )


def degeneration_scores(text: str) -> str:
    """Both scores, for reports."""
    return f"200-word share {min_function_word_share(text):.2f}, 50-word share {min_short_window_share(text):.2f}"
