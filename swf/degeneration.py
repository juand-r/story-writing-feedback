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


def min_function_word_share(text: str) -> float:
    """Lowest share of function words over sliding 200-word windows (whole text if shorter)."""
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) <= FUNCTION_WORD_WINDOW:
        return sum(w in FUNCTION_WORDS for w in words) / max(len(words), 1)
    return min(
        sum(w in FUNCTION_WORDS for w in words[i : i + FUNCTION_WORD_WINDOW]) / FUNCTION_WORD_WINDOW
        for i in range(0, len(words) - FUNCTION_WORD_WINDOW + 1, FUNCTION_WORD_STEP)
    )


def is_degenerate(text: str) -> bool:
    """True if some 200-word stretch of the text is word salad."""
    return min_function_word_share(text) < DEGENERATE_FUNCTION_WORD_SHARE
