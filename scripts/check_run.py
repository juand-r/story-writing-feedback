"""Check one model's result store against the red-team pass criteria, before anything is analysed.

Usage (project root):
    .venv/bin/python scripts/check_run.py --config configs/canary/llama-3.1-8b.toml [--report out.md]

Hard checks (any failure gives exit code 1):
  * every story has a record for every stage (P0, P1, four editors, R1, R2–R5, R2x–R5x);
  * no truncated records and no failures other than letter parsing; letter-parse failures
    are allowed up to MAX_LETTER_PARSE_FAILURE_SHARE of letters (red-team brief), each listed;
  * API models were sent their full output limit;
  * open models: the vLLM server's context length equals --max-model-len (docs/run-settings.md);
  * the settings sent match the config (temperature, top_p, seed, effort, thinking switch);
  * open models produced no thinking text;
  * R2–R5 differ from each other, and not every revision of a story equals its draft;
  * mismatched-letter donors: never the story itself or its prompt group, each story
    donates once.
Soft checks (reported for reading, never a pass/fail by themselves): single revisions
unchanged from the draft (an author may ignore a letter, especially a mismatched one), letter quotation
accuracy, CONCUR/NOT YET/EXTEND/DIVERGE labels, length ratios, repetition and non-ASCII
signs of degenerate text. Numbers do not replace reading the outputs.
"""

import argparse
import difflib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swf.backends.models import get_spec  # noqa: E402
from swf.donors import load_groups  # noqa: E402
from swf.pipeline import (  # noqa: E402
    LETTER_PARSE_FAILURE,
    STAGE_AUTHOR_NOTE,
    STAGE_CONTINUATION,
    STAGE_SELF_REVISION,
    STATUS_OK,
    load_config,
    stage_names,
)
from swf.prompts import Lens  # noqa: E402

THINK_MARKERS = ("<think>", "</think>", "<|channel>", "<channel|>", "<start_of_thinking>")
UNCHANGED_SIMILARITY = 0.98  # word-level similarity at or above this counts as "unchanged"
REPEAT_NGRAM = 4
REPEAT_SHARE_FLAG = 0.15  # share of 4-word sequences that are repeats; above this, flag for reading
NON_ASCII_SHARE_FLAG = 0.05  # share of letters outside ASCII (curly quotes excluded); above this, flag
CURLY = "‘’“”—–…«»"
AIMS_LABELS = ("CONCUR", "NOT YET", "EXTEND", "DIVERGE")
MAX_LETTER_PARSE_FAILURE_SHARE = 0.10  # red-team brief: at least 90% of letters parse


def similarity(a: str, b: str) -> float:
    """Word-level similarity in [0, 1] (difflib ratio over word lists)."""
    return difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def repeat_share(text: str, n: int = REPEAT_NGRAM) -> float:
    """Share of word n-grams that occur more than once in the text."""
    words = text.lower().split()
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0
    counts = Counter(grams)
    return sum(c for c in counts.values() if c > 1) / len(grams)


def non_ascii_share(text: str) -> float:
    """Share of characters outside ASCII, ignoring typographic quotes and dashes."""
    chars = [c for c in text if not c.isspace() and c not in CURLY]
    return sum(ord(c) > 127 for c in chars) / max(len(chars), 1)


def expected_settings(config) -> dict:
    """What the config says each request should send (only keys we can check)."""
    s, args = config.sampling, config.backend_args
    expected = {"temperature": s.temperature, "top_p": s.top_p, "seed": s.seed}
    if "reasoning_effort" in args:
        expected["reasoning_effort"] = args["reasoning_effort"]
    if "effort" in args:
        expected["output_config"] = {"effort": args["effort"]}
    if "extra_body" in args:
        expected["extra_body"] = args["extra_body"]
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="also write the report to this file")
    parser.add_argument(
        "--max-model-len", type=int, help="required for open (vLLM) models: the context length the server must report"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    records = [json.loads(line) for line in open(config.store_path, encoding="utf-8") if line.strip()]
    hard: list[str] = []
    lines = [f"# Check of {config.store_path} ({config.model})", "", f"records: {len(records)}"]

    editor_stages, matched, mismatched = stage_names(config.editors_see_author_note)

    # 1. Completeness: every story has every stage.
    expected_stages = {STAGE_CONTINUATION, STAGE_AUTHOR_NOTE, STAGE_SELF_REVISION}
    expected_stages |= set(editor_stages.values()) | set(matched.values())
    if config.mismatched_letters:
        expected_stages |= set(mismatched.values())
    present: dict[str, set[str]] = defaultdict(set)
    for r in records:
        present[r["story_key"]].add(r["stage"])
    lines.append(f"stories: {len(present)}; stages expected per story: {len(expected_stages)}")
    for story, stages in sorted(present.items()):
        missing = expected_stages - stages
        if missing:
            hard.append(f"{story}: missing stages {sorted(missing)}")

    # 2. Status. Letter-parse failures are allowed up to a share of letters; all else is hard.
    statuses = Counter(r["status"] for r in records)
    lines.append(f"status counts: {dict(statuses)}")
    n_letters = sum(r["stage"] in set(editor_stages.values()) for r in records)
    parse_failures = [r for r in records if (r["failure_reason"] or "").startswith(LETTER_PARSE_FAILURE)]
    for r in records:
        if r["status"] != STATUS_OK and r not in parse_failures:
            hard.append(f"{r['request_id']}: {r['status']} ({r['failure_reason']})")
    lines.append(f"letter-parse failures: {len(parse_failures)}/{n_letters} letters (each must be read)")
    for r in parse_failures:
        lines.append(f"  - {r['request_id']}: {r['failure_reason']}")
    if n_letters and len(parse_failures) / n_letters > MAX_LETTER_PARSE_FAILURE_SHARE:
        hard.append(
            f"letter-parse failures {len(parse_failures)}/{n_letters} exceed {MAX_LETTER_PARSE_FAILURE_SHARE:.0%}"
        )

    # 2. Settings actually sent.
    expected = expected_settings(config)
    spec = get_spec(config.model)
    if spec.max_output_tokens is not None:  # API models: the full limit must be sent
        key = "max_tokens" if spec.backend == "anthropic" else "max_completion_tokens"
        expected[key] = spec.max_output_tokens
    for r in records:
        sent = r["result"]["extra"].get("sent_params", {})
        for key, value in expected.items():
            got = sent.get(key)
            if key == "extra_body":
                got = sent.get("extra_body")
            if got != value:
                hard.append(f"{r['request_id']}: sent {key}={got!r}, config says {value!r}")
                break

    # 3. Thinking text from open models (vLLM backends).
    is_open = "base_url" in config.backend_args
    n_thinking = 0
    for r in records:
        res = r["result"]
        leaked = any(m in res["text"] for m in THINK_MARKERS)
        if is_open and (res["reasoning"] or leaked):
            n_thinking += 1
            hard.append(f"{r['request_id']}: thinking text present (reasoning field or marker in text)")
    lines.append(f"open model: {is_open}; records with thinking text: {n_thinking}")
    if is_open:
        if args.max_model_len is None:
            parser.error("--max-model-len is required for an open (vLLM) model")
        lens_seen = Counter(r["result"]["extra"].get("server_max_model_len") for r in records)
        lines.append(f"server max_model_len: {dict(lens_seen)}")
        if set(lens_seen) != {args.max_model_len}:
            hard.append(f"server max_model_len {dict(lens_seen)}, expected {args.max_model_len}")

    # 3b. Drafts: length against the target, and whether the draft repeats Part One (soft).
    lines += ["", "## Drafts (words / target; first 200 characters found in Part One?)"]
    for r in records:
        if r["stage"] != STAGE_CONTINUATION or r["status"] != STATUS_OK:
            continue
        user = r["result"]["request"]["user"]
        target = int(re.search(r"approximately (\d+) words", user).group(1))
        part_one = user.split("STORY SO FAR:\n", 1)[1]
        text = r["result"]["text"]
        repeats = text.strip()[:200] in part_one
        lines.append(f"- {r['story_key']}: {len(text.split())}/{target} words; repeats Part One: {repeats}")

    # 4. Revisions vs draft, and between conditions.
    by_story: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in records:
        by_story[r["story_key"]][r["stage"]] = r
    lines += ["", "## Revisions (word-level similarity to the draft; 1.0 = identical)"]
    for story, stages in sorted(by_story.items()):
        draft = stages.get(STAGE_CONTINUATION, {}).get("result", {}).get("text")
        if not draft:
            continue
        row = []
        rev_texts = {}
        unchanged: list[str] = []
        for stage, rec in sorted(stages.items()):
            if not stage.startswith("R") or rec["status"] != STATUS_OK:
                continue
            text = rec["result"]["text"]
            sim = similarity(draft, text)
            rev_texts[stage] = text
            ratio = rec["checks"].get("length", {}).get("ratio")
            row.append(f"{stage}={sim:.2f}" + (f"(len×{ratio:.2f})" if ratio else ""))
            if sim >= UNCHANGED_SIMILARITY:
                unchanged.append(f"{rec['request_id']} ({sim:.3f})")
        lines.append(f"- {story}: " + ", ".join(row))
        if unchanged:
            lines.append(f"  unchanged from the draft (read these): {', '.join(unchanged)}")
        if rev_texts and len(unchanged) == len(rev_texts):
            hard.append(f"{story}: every revision is unchanged from the draft (is the letter reaching the model?)")
        matched_texts = [rev_texts[matched[lens]] for lens in Lens if matched[lens] in rev_texts]
        if len(matched_texts) != len(set(matched_texts)):
            hard.append(f"{story}: two of R2–R5 are identical")
        if STAGE_SELF_REVISION in rev_texts and rev_texts[STAGE_SELF_REVISION] in matched_texts:
            hard.append(f"{story}: R1 is identical to a letter revision")

    # 5. Donors.
    if config.mismatched_letters:
        groups = load_groups(config.donor_groups_path) if config.donor_groups_path else {}
        donors = {r["story_key"]: r["donor_story_key"] for r in records if r.get("donor_story_key")}
        for story, donor in donors.items():
            if donor == story or (groups and groups[story] == groups[donor]):
                hard.append(f"{story}: invalid donor {donor}")
        donated = Counter(donors.values())
        if any(c > 1 for c in donated.values()):
            hard.append(f"a story donates more than once: {donated}")
        lines += ["", f"donors: {donors}"]

    # 6. Editors (soft).
    lines += ["", "## Editor letters"]
    for lens in Lens:
        recs = [r for r in records if r["stage"] == editor_stages[lens]]
        quotes = [q for r in recs if r["status"] == STATUS_OK for q in r["checks"]["letter_quotations_in_story"]]
        verbatim = sum(q["verbatim_ignoring_whitespace"] for q in quotes)
        lines.append(
            f"- {lens.value}: {len(recs)} letters, {sum(r['status'] == STATUS_OK for r in recs)} parsed; "
            f"quotations found in the story: {verbatim}/{len(quotes)}"
        )
        if lens is Lens.AUTHOR_NOTE:
            labels = Counter()
            for r in recs:
                if r["status"] == STATUS_OK:
                    for label in AIMS_LABELS:
                        labels[label] += len(re.findall(rf"\b{label}\b", r["checks"]["letter"]))
            lines.append(f"  aims labels: {dict(labels)}")

    # 7. Degeneration signs (soft) on drafts and revisions.
    lines += ["", "## Texts flagged for reading (repetition or non-ASCII)"]
    flagged = 0
    for r in records:
        if r["status"] != STATUS_OK or not (r["stage"] == STAGE_CONTINUATION or r["stage"].startswith("R")):
            continue
        text = r["result"]["text"]
        rep, non_ascii = repeat_share(text), non_ascii_share(text)
        if rep > REPEAT_SHARE_FLAG or non_ascii > NON_ASCII_SHARE_FLAG:
            flagged += 1
            lines.append(f"- {r['request_id']}: repeated 4-grams {rep:.2f}, non-ASCII {non_ascii:.2f}")
    if not flagged:
        lines.append("- none")

    lines += ["", f"## HARD FAILURES: {len(hard)}"] + [f"- {h}" for h in hard[:200]]
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report + "\n", encoding="utf-8")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
