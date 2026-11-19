"""Check one model's result store against the red-team pass criteria, before anything is analysed.

Used by scripts/check_run.py. ``check_store`` returns the report lines and the list of hard
failures; a run passes only if there are no hard failures.

Hard checks:
  * every expected story has a record for every stage (P0, P1, four editors, R1, R2–R5,
    R2x–R5x), except revisions skipped because their letter failed to parse (listed);
  * no truncated records and no failures other than letter parsing; letter-parse failures
    are allowed up to MAX_LETTER_PARSE_FAILURE_SHARE of letters (red-team brief), each listed. A
    revision cut off by the length limit and written again with a new seed (2026-11-18; "|attempt=N")
    is fine when a later try is ok;
  * the settings sent match the config: temperature, top_p, the per-request seed, effort,
    the thinking switch, and the full output limit for API models;
  * open models: the vLLM server's context length is the expected one, and no thinking text;
  * R2–R5 differ from each other, R1 differs from them, and not every revision equals the draft;
  * mismatched-letter donors: never the story itself or its prompt group, each story donates once;
  * no word salad in any text (swf.degeneration.is_degenerate). A word-salad letter that was
    discarded and rewritten (2026-11-18; "|attempt=N" ids) is fine when a usable try exists;
  * every letter-based revision's prompt contains the usable letter (never a discarded try).
Soft checks (reported for reading, never pass/fail by themselves): single revisions unchanged
from the draft (an author may ignore a letter, especially a mismatched one), letter quotation
accuracy, aims labels, draft and revision length, text repeating Part One, repetition and
non-ASCII signs of degenerate text, characters from non-Latin scripts, drafts and revisions that
open with a remark ("Here is the revised Part Two:"). Numbers do not replace reading the outputs.
"""

import difflib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from swf.backends.base import vllm_extra_body
from swf.backends.models import MODEL_SPECS
from swf.degeneration import (  # noqa: F401  (re-exported: scripts import them from swf.checks)
    DEGENERATE_FUNCTION_WORD_SHARE,
    FUNCTION_WORD_STEP,
    FUNCTION_WORD_WINDOW,
    FUNCTION_WORDS,
    degeneration_scores,
    is_degenerate,
    min_function_word_share,
)
from swf.donors import assign_donors, load_groups
from swf.parse import LetterParseError, extract_letter, is_declined_revision
from swf.pipeline import (
    EDITOR_PREFIX,
    LETTER_PARSE_FAILURE,
    ROLE_AUTHOR,
    ROLE_EDITOR,
    STAGE_AUTHOR_NOTE,
    STAGE_CONTINUATION,
    STAGE_SELF_REVISION,
    STATUS_OK,
    STATUS_TRUNCATED,
    PipelineConfig,
    SamplingConfig,
    is_degenerate_letter_record,
    request_seed,
    stage_names,
)
from swf.prompts import Lens

THINK_MARKERS = ("<think>", "</think>", "<|channel>", "<channel|>", "<start_of_thinking>")
UNCHANGED_SIMILARITY = 0.98  # word-level similarity at or above this counts as "unchanged"
REPEAT_NGRAM = 4
REPEAT_SHARE_FLAG = 0.15  # share of 4-word sequences that are repeats; above this, flag for reading
NON_ASCII_SHARE_FLAG = 0.05  # share of characters outside ASCII (typographic marks excluded)
TYPOGRAPHIC = "‘’“”—–…«»"
AIMS_LABELS = ("CONCUR", "NOT YET", "EXTEND", "DIVERGE")
MAX_LETTER_PARSE_FAILURE_SHARE = 0.10  # red-team brief: at least 90% of letters parse
PREFIX_PROBE_CHARS = 200  # a text whose first 200 characters occur in Part One repeats Part One
LATIN_END = 0x024F  # Basic Latin through Latin Extended-B
GENERAL_PUNCTUATION = range(0x2000, 0x2070)  # curly quotes, dashes, ellipsis: normal English prose
MIN_FOREIGN_CHARS = 2


def foreign_chars(text: str) -> int:
    """Characters outside the Latin scripts and general punctuation (CJK, Cyrillic, Arabic, Thai, ...).
    Guillemets (used for quotations in letters) are Latin-1 and do not count."""
    return sum(ord(c) > LATIN_END and ord(c) not in GENERAL_PUNCTUATION for c in text)


# Remarks about the task instead of story text (the prompts forbid them). Widened 2026-11-18 after the
# data validator found misses in canary v4 (Llama, and one Opus note about a mismatched letter).
META_WORDS = r"(part two|revis\w*|draft|editor|letter|manuscript|suggestions?|changes?)"
REMARK_OPENING = re.compile(
    r"^\s*(here is|here's|here are|below is|(sure|certainly|of course|okay)[,!.]\s*(here|below|i('ll| will| have))|"
    r"given the (editor|letter|note|suggestion|feedback)|based on the (editor|letter|feedback|suggestion)|"
    r"after (reviewing|reading|considering) (the editor|your|my draft|the feedback|the suggestions)|"
    r"(the )?editor'?s letter|"
    r"a note (before|on|about) the|(the )?revised (version of )?part two|part two \(revised\))",
    re.IGNORECASE,
)
REMARK_CLOSING = re.compile(
    r"^\s*(in (this|the) revis\w*|this revis\w*|the revised (version|part two)\b|these (revisions|changes)|"
    r"i made the following|i('ve| have)( also)? (tried|made|revised|kept|added|changed|cut|focused|aimed|addressed|"
    r"maintained)|i ((decided|chose) to revise|revised) (the|my) (original )?(draft|part two|story)|"
    r"i made [\w ]{0,25}\b(changes|revisions|edits)\b|i did not revise\b|i hope this revis\w* (version|part two)|"
    r"i believe (these|my|the) (revisions|changes)|the editor'?s letter|changes made|revisions made|note:|\(note)",
    re.IGNORECASE,
)
LABEL_WORDS = re.compile(r"\b(part two|revis\w*|draft|version|editor|letter)\b", re.IGNORECASE)
MAX_LABEL_WORDS = 12  # a short first line that names the text is a label, not story
REPEATED_PARAGRAPH_SIMILARITY = 0.8
MIN_PARAGRAPH_WORDS = 30
MAX_REPEATED_PARAGRAPHS = 1  # two or more near-repeats of earlier paragraphs = a repetition loop


def _plain(line: str) -> str:
    """A line without markdown emphasis, heading marks or wrapping brackets."""
    return line.strip().strip("*_#>[]").strip()


def first_line(text: str) -> str:
    return text.strip().split("\n", 1)[0].strip()


def opens_with_remark(text: str) -> bool:
    """True if the text starts with a remark or label ("Here is the revised Part Two:") rather than story."""
    line = _plain(first_line(text)).lstrip("(").strip("*_ ")
    is_label = (
        len(line.split()) <= MAX_LABEL_WORDS
        and bool(LABEL_WORDS.search(line))
        and (line.endswith(":") or not re.search(r"[.!?\"\u201d]$", line))
    )
    return bool(REMARK_OPENING.match(line)) or is_label


def last_paragraph(text: str) -> str:
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return paragraphs[-1].strip() if paragraphs else ""


def closes_with_remark(text: str) -> bool:
    """True if one of the last two paragraphs is a remark about the revision ("In this revised version,
    I've ...", "I made the following changes:" followed by a bullet list)."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    for paragraph in paragraphs[-2:]:
        if REMARK_CLOSING.match(_plain(paragraph)):
            return True
    return False


def repeated_paragraphs(text: str) -> int:
    """How many long paragraphs nearly repeat an earlier one (word similarity >= 0.8)."""
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if len(p.split()) >= MIN_PARAGRAPH_WORDS]
    return sum(
        any(similarity(p, earlier) >= REPEATED_PARAGRAPH_SIMILARITY for earlier in paragraphs[:i])
        for i, p in enumerate(paragraphs)
    )


DRAFT_LENGTH_FLAG = 3.0  # drafts longer than this times the target are flagged for reading


@dataclass
class CheckResult:
    """Report lines (markdown) and hard failures."""

    lines: list[str] = field(default_factory=list)
    hard: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True when there are no hard failures."""
        return not self.hard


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
    chars = [c for c in text if not c.isspace() and c not in TYPOGRAPHIC]
    return sum(ord(c) > 127 for c in chars) / max(len(chars), 1)


def _role_settings(config: PipelineConfig, role: str) -> tuple[str, SamplingConfig, dict]:
    """(model, sampling, backend args) of whichever model wrote a record of this role."""
    if role == ROLE_EDITOR:
        if config.editor is None:
            raise ValueError("an editor record, but the config has no [editor]")
        return config.editor.model, config.editor.sampling, config.editor.backend_args
    return config.model, config.sampling, config.backend_args


def is_open_role(config: PipelineConfig, role: str) -> bool:
    """True if the model of this role is served by vLLM (has a base_url)."""
    return "base_url" in _role_settings(config, role)[2]


def expected_settings(config: PipelineConfig, request_id: str, role: str = ROLE_AUTHOR) -> dict:
    """What the config says this request should have sent (only keys we can check)."""
    model, s, args = _role_settings(config, role)
    expected = {
        "temperature": s.temperature,
        "top_p": s.top_p,
        "seed": None if s.seed is None else request_seed(s.seed, request_id),
        "presence_penalty": s.presence_penalty,
    }
    if "reasoning_effort" in args:
        expected["reasoning_effort"] = args["reasoning_effort"]
    if "effort" in args:
        expected["output_config"] = {"effort": args["effort"]}
    # top_k / min_p / repetition_penalty go here; None = nothing may be sent in the body.
    expected["extra_body"] = vllm_extra_body(args.get("extra_body"), s)
    spec = MODEL_SPECS.get(model)  # None only for the test FakeBackend's model
    if spec is not None and spec.max_output_tokens is not None:  # API models: the full output limit must be sent
        expected["max_tokens" if spec.backend == "anthropic" else "max_completion_tokens"] = spec.max_output_tokens
    return expected


def _part_one_from_prompt(user: str, label: str, end_label: str | None) -> str:
    part = user.split(label, 1)[1]
    return part.split(end_label, 1)[0] if end_label else part


def check_store(
    config: PipelineConfig, records: list[dict], story_keys: list[str], max_model_len: int | None = None
) -> CheckResult:
    """Run every check on one model's records.

    Args:
        config: The run config the records were produced with.
        records: Parsed lines of the result store.
        story_keys: The stories the run was supposed to cover.
        max_model_len: Required for open (vLLM) models: the context length the server must report.

    Returns:
        Report lines and hard failures.
    """
    out = CheckResult()
    lines, hard = out.lines, out.hard
    roles = {r.get("role", ROLE_AUTHOR) for r in records}
    any_open = any(is_open_role(config, role) for role in roles | {ROLE_AUTHOR})
    if any_open and max_model_len is None:
        raise ValueError("max_model_len is required when the author or the editor is an open (vLLM) model")
    editor_stages, matched, mismatched = stage_names(config.editors_see_author_note)
    editor_stage_set = set(editor_stages.values())
    lens_of_editor = {stage: lens for lens, stage in editor_stages.items()}
    lines += [f"# Check of {config.store_path} ({config.model})", "", f"records: {len(records)}"]

    # 1. Status. Letter-parse failures are allowed up to a share of letters; everything else is hard.
    statuses = Counter(r["status"] for r in records)
    lines.append(f"status counts: {dict(statuses)}")
    # Letters: one group per (story, editor stage), holding every try. Since 2026-11-18 a word-salad
    # letter is discarded and written again ("|attempt=2", "|attempt=3"); a discarded try with a
    # usable replacement is fine. The usable letter is the first try that is not word salad.
    letter_groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in records:
        if r["stage"] in editor_stage_set:
            letter_groups[(r["story_key"], r["stage"])].append(r)
    discarded_ids: set[str] = set()  # word-salad tries that a later usable try replaced
    unreplaced_salad: list[dict] = []  # groups whose every try is word salad (last try listed)
    for group in letter_groups.values():
        salad = [r for r in group if is_degenerate_letter_record(r)]
        if len(salad) < len(group):
            discarded_ids |= {r["request_id"] for r in salad}
        else:
            unreplaced_salad.append(group[-1])
    if discarded_ids:
        lines.append(f"word-salad letters discarded and rewritten: {sorted(discarded_ids)}")
    # Revisions: since 2026-11-18 a revision cut off by the length limit is written again
    # ("|attempt=2", "|attempt=3"); a cut-off try is fine when a later try of the same revision is ok.
    revision_groups: dict[tuple[str, str, str | None], list[dict]] = defaultdict(list)
    for r in records:
        if r["stage"].startswith("R"):
            revision_groups[(r["story_key"], r["stage"], r["donor_story_key"])].append(r)
    rewritten_revisions: set[str] = set()
    for group in revision_groups.values():
        if any(r["status"] == STATUS_OK for r in group):
            rewritten_revisions |= {r["request_id"] for r in group if r["status"] == STATUS_TRUNCATED}
    if rewritten_revisions:
        lines.append(f"revisions cut off and written again: {sorted(rewritten_revisions)}")
    discarded_ids |= rewritten_revisions
    # A letter that failed to parse when stored but parses with the current parser is recovered
    # (the pipeline uses it too, see run_pipeline); only letters that still fail count.
    parse_failures, recovered = [], []
    for r in records:
        if (r["failure_reason"] or "").startswith(LETTER_PARSE_FAILURE) and r["request_id"] not in discarded_ids:
            try:
                extract_letter(r["result"]["text"])
                recovered.append(r)
            except LetterParseError:
                parse_failures.append(r)
    if recovered:
        lines.append(f"letters recovered by the current parser: {[r['request_id'] for r in recovered]}")
    parse_failure_ids = {r["request_id"] for r in parse_failures + recovered}
    for r in records:
        if r["status"] != STATUS_OK and r["request_id"] not in parse_failure_ids | discarded_ids:
            hard.append(f"{r['request_id']}: {r['status']} ({r['failure_reason']})")
    n_letters = len(letter_groups)
    lines.append(f"letter-parse failures: {len(parse_failures)}/{n_letters} letters (read each one)")
    lines += [f"  - {r['request_id']}: {r['failure_reason']}" for r in parse_failures]
    if n_letters and len(parse_failures) / n_letters > MAX_LETTER_PARSE_FAILURE_SHARE:
        hard.append(
            f"letter-parse failures {len(parse_failures)}/{n_letters} exceed {MAX_LETTER_PARSE_FAILURE_SHARE:.0%}"
        )

    # 2. Completeness. A failed letter means its matched revision (same story) and the
    # mismatched revision of the story it was donated to are never run; those are listed, not failed.
    donors = {}
    if config.mismatched_letters:
        groups = load_groups(config.donor_groups_path) if config.donor_groups_path else None
        donors = assign_donors(story_keys, config.donor_seed, groups)
    excused: set[tuple[str, str]] = set()
    for r in parse_failures + unreplaced_salad:
        lens = lens_of_editor[r["stage"]]
        excused.add((r["story_key"], matched[lens]))
        excused |= {(story, mismatched[lens]) for story, donor in donors.items() if donor == r["story_key"]}
    expected_stages = {STAGE_CONTINUATION, STAGE_AUTHOR_NOTE, STAGE_SELF_REVISION} | editor_stage_set
    expected_stages |= set(matched.values()) | (set(mismatched.values()) if config.mismatched_letters else set())
    present: dict[str, set[str]] = defaultdict(set)
    for r in records:
        present[r["story_key"]].add(r["stage"])
    lines.append(
        f"stories expected: {len(story_keys)}, with records: {len(present)}; stages per story: {len(expected_stages)}"
    )
    for story in sorted(set(present) - set(story_keys)):
        hard.append(f"{story}: records for a story that is not in the run")
    for story in sorted(story_keys):
        missing = {stage for stage in expected_stages - present[story] if (story, stage) not in excused}
        if missing:
            hard.append(f"{story}: missing stages {sorted(missing)}")
    if excused:
        lines.append(f"revisions not run because their letter failed (parse or word salad): {sorted(excused)}")

    # 2b. Every letter-based revision was given the usable letter (never a discarded word-salad try).
    usable_letter: dict[tuple[str, str], str] = {}
    for key, group in letter_groups.items():
        good = [r for r in group if not is_degenerate_letter_record(r)]
        if good and good[0]["status"] == STATUS_OK:
            usable_letter[key] = good[0]["checks"]["letter"]
        elif good and good[0]["request_id"] in {x["request_id"] for x in recovered}:
            usable_letter[key] = extract_letter(good[0]["result"]["text"])
    revision_stages = set(matched.values()) | set(mismatched.values())
    for r in records:
        if r["stage"] not in revision_stages or r["status"] != STATUS_OK:
            continue
        letter_story = r["donor_story_key"] or r["story_key"]
        letter = usable_letter.get((letter_story, editor_stages[Lens(r["lens"])]))
        if letter is None or letter not in r["result"]["request"]["user"]:
            hard.append(f"{r['request_id']}: its prompt does not contain the usable letter for {letter_story}")

    # 3a. Which model wrote each record: letters from the editor (or the author, if no [editor]),
    # everything else from the author; the role, the request id and the reported model must agree.
    for r in records:
        is_letter = r["stage"] in editor_stage_set
        want_role = ROLE_EDITOR if (is_letter and config.editor is not None) else ROLE_AUTHOR
        want_model = config.editor.model if want_role == ROLE_EDITOR else config.model
        role = r.get("role", ROLE_AUTHOR)
        has_editor_tag = f"|{EDITOR_PREFIX}" in r["request_id"]
        problems = []
        if role != want_role:
            problems.append(f"role {role!r} (expected {want_role!r})")
        if has_editor_tag != (want_role == ROLE_EDITOR) or (
            want_role == ROLE_EDITOR and not r["request_id"].endswith(f"|{EDITOR_PREFIX}{want_model}")
        ):
            problems.append("request id editor tag does not match")
        if r["result"]["model"] != want_model:
            problems.append(f"written by {r['result']['model']!r} (expected {want_model!r})")
        if problems:
            hard.append(f"{r['request_id']}: " + "; ".join(problems))

    # 3b. Settings actually sent; every wrong key is reported.
    for r in records:
        sent = r["result"]["extra"].get("sent_params", {})
        wrong = [
            f"{key}={sent.get(key)!r} (config: {value!r})"
            for key, value in expected_settings(config, r["request_id"], r.get("role", ROLE_AUTHOR)).items()
            if sent.get(key) != value
        ]
        if wrong:
            hard.append(f"{r['request_id']}: sent " + ", ".join(wrong))

    # 4. Open models (author or editor): no thinking text, and the server context length.
    n_thinking = 0
    open_records = [r for r in records if is_open_role(config, r.get("role", ROLE_AUTHOR))]
    for r in open_records:
        res = r["result"]
        if res["reasoning"] or any(m in res["text"] for m in THINK_MARKERS):
            n_thinking += 1
            hard.append(f"{r['request_id']}: thinking text present (reasoning field or marker in text)")
    editor_label = config.editor.model if config.editor else "(author)"
    lines.append(f"author: {config.model}; editor: {editor_label}; roles in store: {sorted(roles)}")
    lines.append(f"records from open (vLLM) models: {len(open_records)}; with thinking text: {n_thinking}")
    if open_records:
        seen = Counter(r["result"]["extra"].get("server_max_model_len") for r in open_records)
        lines.append(f"server max_model_len: {dict(seen)}")
        if set(seen) != {max_model_len}:
            hard.append(f"server max_model_len {dict(seen)}, expected {max_model_len}")

    # 5. Drafts (soft): length against the target; repeating Part One.
    lines += ["", "## Drafts (words / target; does it start by repeating Part One?)"]
    for r in records:
        if r["stage"] != STAGE_CONTINUATION or r["status"] != STATUS_OK:
            continue
        user = r["result"]["request"]["user"]
        target = int(re.search(r"approximately (\d+) words", user).group(1))
        part_one = _part_one_from_prompt(user, "STORY SO FAR:\n", None)
        text = r["result"]["text"]
        ratio = len(text.split()) / target
        lines.append(
            f"- {r['story_key']}: {len(text.split())}/{target} words ({ratio:.2f}x); "
            f"repeats Part One: {text.strip()[:PREFIX_PROBE_CHARS] in part_one}"
            + (" — FAR OVER TARGET, read it" if ratio > DRAFT_LENGTH_FLAG else "")
        )

    # 6. Revisions: similarity to the draft; identical conditions; repeating Part One.
    by_story: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in records:
        by_story[r["story_key"]][r["stage"]] = r
    lines += ["", "## Revisions (word-level similarity to the draft, 1.0 = identical; length ratio)"]
    for story, stages in sorted(by_story.items()):
        draft = stages.get(STAGE_CONTINUATION, {}).get("result", {}).get("text")
        if not draft:
            continue
        row, texts, unchanged, repeats = [], {}, [], []
        for stage, rec in sorted(stages.items()):
            if not stage.startswith("R") or rec["status"] != STATUS_OK:
                continue
            text = rec["result"]["text"]
            texts[stage] = text
            sim = similarity(draft, text)
            ratio = rec["checks"].get("length", {}).get("ratio")
            row.append(f"{stage}={sim:.2f}" + (f"(len×{ratio:.2f})" if ratio else ""))
            if sim >= UNCHANGED_SIMILARITY:
                unchanged.append(f"{stage} ({sim:.3f})")
            part_one = _part_one_from_prompt(rec["result"]["request"]["user"], "PART ONE (fixed):\n", "\n\nPART TWO")
            if text.strip()[:PREFIX_PROBE_CHARS] in part_one:
                repeats.append(stage)
        lines.append(f"- {story}: " + ", ".join(row))
        if unchanged:
            lines.append(f"  unchanged from the draft (read these): {', '.join(unchanged)}")
        if repeats:
            lines.append(f"  starts by repeating Part One (read these): {', '.join(repeats)}")
        if texts and len(unchanged) == len(texts):
            hard.append(f"{story}: every revision is unchanged from the draft (is the letter reaching the model?)")
        matched_texts = [texts[matched[lens]] for lens in Lens if matched[lens] in texts]
        if len(matched_texts) != len(set(matched_texts)):
            hard.append(f"{story}: two of R2–R5 are identical")
        if STAGE_SELF_REVISION in texts and texts[STAGE_SELF_REVISION] in matched_texts:
            hard.append(f"{story}: R1 is identical to a letter revision")

    # 7. Donors.
    if config.mismatched_letters:
        groups = load_groups(config.donor_groups_path) if config.donor_groups_path else {}
        used = {r["story_key"]: r["donor_story_key"] for r in records if r.get("donor_story_key")}
        for story, donor in used.items():
            if donor == story or (groups and groups[story] == groups[donor]):
                hard.append(f"{story}: invalid donor {donor}")
            if donors and donors.get(story) != donor:
                hard.append(f"{story}: donor {donor}, but the assignment for this run gives {donors.get(story)}")
        donated = Counter(used.values())
        if any(c > 1 for c in donated.values()):
            hard.append(f"a story donates more than once: {dict(donated)}")
        lines += ["", f"donors: {used}"]

    # 8. Editors (soft).
    lines += ["", "## Editor letters"]
    for lens in Lens:
        recs = [r for r in records if r["stage"] == editor_stages[lens] and r["request_id"] not in discarded_ids]
        ok = [r for r in recs if r["status"] == STATUS_OK]
        quotes = [q for r in ok for q in r["checks"]["letter_quotations_in_story"]]
        found = sum(q["verbatim_ignoring_whitespace"] for q in quotes)
        words = [len(r["checks"]["letter"].split()) for r in ok]
        headings_ok = sum(bool(r["checks"].get("letter_headings", {}).get("ok")) for r in ok)
        lines.append(
            f"- {lens.value}: {len(recs)} letters, {len(ok)} parsed; quotations found in the story: "
            f"{found}/{len(quotes)}; all required headings in order: {headings_ok}/{len(ok)}; letter words: {words}"
        )
        if lens is Lens.AUTHOR_NOTE:
            labels = Counter()
            for r in ok:
                for label in AIMS_LABELS:
                    labels[label] += len(re.findall(rf"\b{label}\b", r["checks"]["letter"]))
            lines.append(f"  aims labels: {dict(labels)}")

    # 9a. Degeneration (hard): any text (draft, note, letter, revision) that turns into word salad.
    degenerate = []
    for r in records:
        if r["status"] != STATUS_OK and not (r["failure_reason"] or "").startswith(LETTER_PARSE_FAILURE):
            continue  # failed records (including word-salad letters) are reported in section 1
        if r["request_id"] in discarded_ids:
            continue  # a word-salad letter written before 2026-11-18 and since replaced
        if is_degenerate(r["result"]["text"]):
            degenerate.append(r["request_id"])
            hard.append(f"{r['request_id']}: degenerate text ({degeneration_scores(r['result']['text'])})")
    lines += ["", f"## Degenerate (word-salad) texts: {len(degenerate)}"]

    # 9a. Characters from non-Latin scripts in any text, letters included (soft). Qwen warns its
    # presence penalty can cause language mixing; the letters are written with it (2026-11-18).
    mixed = [(r["request_id"], foreign_chars(r["result"]["text"])) for r in records if r["status"] == STATUS_OK]
    mixed = [(rid, n) for rid, n in mixed if n >= MIN_FOREIGN_CHARS]
    lines += ["", f"## Texts with characters from non-Latin scripts (CJK, Cyrillic, Arabic, ...): {len(mixed)}"]
    lines += [f"- {rid}: {n} such characters" for rid, n in mixed]

    # 9c. Drafts and revisions that open with a remark or label instead of story text (soft; the
    # prompts forbid it). Added 2026-11-18: 19 of 45 Llama revisions at 0.6 / 0.9 began like
    # "Here is the revised Part Two, incorporating the editor's suggestions:".
    preambles = [
        (r["request_id"], first_line(r["result"]["text"]))
        for r in records
        if r["status"] == STATUS_OK
        and (r["stage"] == STAGE_CONTINUATION or r["stage"].startswith("R"))
        and opens_with_remark(r["result"]["text"])
    ]
    lines += ["", f"## Drafts and revisions that open with a remark or label: {len(preambles)}"]
    lines += [f"- {rid}: {line[:100]!r}" for rid, line in preambles]
    story_texts = [
        r
        for r in records
        if r["status"] == STATUS_OK and (r["stage"] == STAGE_CONTINUATION or r["stage"].startswith("R"))
    ]
    closings = [
        (r["request_id"], last_paragraph(r["result"]["text"]))
        for r in story_texts
        if closes_with_remark(r["result"]["text"])
    ]
    lines += ["", f"## Drafts and revisions that end with a remark about the revision: {len(closings)}"]
    lines += [f"- {rid}: {par[:120]!r}" for rid, par in closings]
    loops = [(r["request_id"], repeated_paragraphs(r["result"]["text"])) for r in story_texts]
    loops = [(rid, n) for rid, n in loops if n > MAX_REPEATED_PARAGRAPHS]
    lines += ["", f"## Drafts and revisions that repeat whole paragraphs (2+ near-repeats): {len(loops)}"]
    lines += [f"- {rid}: {n} paragraphs nearly repeat an earlier one" for rid, n in loops]

    # 9d. Revisions where the author declined to revise (soft; allowed by the letter-revision prompt
    # since 2026-11-18: "If you *really* think your draft needs no revisions, please say so briefly").
    # Recomputed from the text (the flag stored at generation time may come from an older rule).
    drafts_by_story = {
        r["story_key"]: r["result"]["text"]
        for r in records
        if r["stage"] == STAGE_CONTINUATION and r["status"] == STATUS_OK
    }
    declined = [
        r
        for r in records
        if r["status"] == STATUS_OK
        and r["stage"].startswith("R")
        and r["story_key"] in drafts_by_story
        and is_declined_revision(drafts_by_story[r["story_key"]], r["result"]["text"])
    ]
    lines += ["", f"## Revisions the author declined to write (a short note instead): {len(declined)}"]
    lines += [f"- {r['request_id']}: {r['result']['text'].strip()[:200]!r}" for r in declined]

    # 9b. Other degeneration signs (soft) on drafts and revisions.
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
        # Gemma-4's thinking markers are special tokens vLLM strips from the text, so leaked
        # thinking would show as plain text starting with "thought".
        if is_open_role(config, r.get("role", ROLE_AUTHOR)) and text.lstrip().lower().startswith("thought"):
            flagged += 1
            lines.append(f"- {r['request_id']}: starts with 'thought' (possible leaked thinking; read it)")
    if not flagged:
        lines.append("- none")

    lines += ["", f"## HARD FAILURES: {len(hard)}"] + [f"- {h}" for h in hard]
    return out


def load_records(path) -> list[dict]:
    """Read a JSONL result store."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
