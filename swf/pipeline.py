"""Run the generate → edit → revise stages for one model over a list of stories.

Stages, in order (each is one ``backend.generate`` call over all stories):

1. ``P0``: the model continues Part One (the draft).
2. ``P1``: the model writes an author's note about its draft.
3. Editors ``E_craft``, ``E_creativity``, ``E_hermeneutic``, ``E_author_note`` (P2 + lens + letter).
4. Revisions: ``R1`` (P3, self-revision with the author's note), ``R2``–``R5`` (P4, one per
   editor letter, in the lens order above) and, when ``mismatched_letters`` is on,
   ``R2x``–``R5x``: P4 with the same lens's letter written by the same model for a
   *different* story (the donor). Each story has one donor for all four lenses, chosen
   by sampling without replacement, excluding the story itself and, if a group file is
   given, its whole group (see ``swf.donors``).

Every ChatResult is appended to a JSONL store as soon as its stage returns. A rerun
skips request ids already stored, after checking that the stored request is identical
to the one it would send now. A response cut off by the length limit
(``finish_reason == "length"``) is recorded as a failure and never fed to a later stage.

CLI: ``python -m swf.pipeline --config run.toml --split test --first-n 3``.
"""

import argparse
import dataclasses
import hashlib
import importlib
import json
import os
import sys
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from swf.backends.base import BatchGenerationError, vllm_extra_body
from swf.data import DEFAULT_DATA_DIR, PARAGRAPH_SEP, TMAS_SPLITS, load_tmas
from swf.degeneration import degeneration_scores, is_degenerate
from swf.donors import assign_donors, load_groups
from swf.parse import (
    REQUIRED_LETTER_HEADINGS,
    LetterParseError,
    check_letter_headings,
    check_quotations,
    check_revision_length,
    extract_letter,
    is_declined_revision,
    word_count,
)
from swf.prompts import (
    Lens,
    Prompt,
    author_note_prompt,
    continuation_prompt,
    editor_prompt,
    letter_revision_prompt,
    self_revision_prompt,
)
from swf.types import ChatRequest, ChatResult, Story

STAGE_CONTINUATION = "P0"
STAGE_AUTHOR_NOTE = "P1"
STAGE_SELF_REVISION = "R1"
LENS_ORDER = (Lens.CRAFT, Lens.CREATIVITY, Lens.HERMENEUTIC, Lens.AUTHOR_NOTE)
EDITOR_STAGES = {lens: f"E_{lens.value}" for lens in LENS_ORDER}
MATCHED_REVISION_STAGES = {lens: f"R{index}" for index, lens in enumerate(LENS_ORDER, start=2)}
MISMATCHED_SUFFIX = "x"
MISMATCHED_REVISION_STAGES = {lens: stage + MISMATCHED_SUFFIX for lens, stage in MATCHED_REVISION_STAGES.items()}
# Added to the stage names of the craft, creativity and meaning editors, and of the
# revisions that use their letters, when those editors are also given the author's
# note. Drafts, notes, R1 and the author's-aims editor keep their names, so one store
# can hold both conditions and both share the same drafts.
SEES_NOTE_SUFFIX = "+note"


def stage_names(editors_see_author_note: bool) -> tuple[dict, dict, dict]:
    """Editor, matched-revision and mismatched-revision stage names for one condition."""

    def tag(lens: Lens, stage: str) -> str:
        return stage + SEES_NOTE_SUFFIX if editors_see_author_note and lens is not Lens.AUTHOR_NOTE else stage

    return (
        {lens: tag(lens, stage) for lens, stage in EDITOR_STAGES.items()},
        {lens: tag(lens, stage) for lens, stage in MATCHED_REVISION_STAGES.items()},
        {lens: tag(lens, stage) for lens, stage in MISMATCHED_REVISION_STAGES.items()},
    )


ID_SEPARATOR = "|"
DONOR_PREFIX = "donor="
EDITOR_PREFIX = "editor="
ROLE_AUTHOR = "author"
ROLE_EDITOR = "editor"
OUTCOME_DEFERRED = "deferred"  # summary outcome: the job belongs to a phase not run now
# JD 2026-11-18: an editor letter that turns into word salad is discarded and written again.
# The discarded answer stays in the store (status failed, reason DEGENERATE_LETTER); the new try
# has its own request id ("...|attempt=2|editor=...") and therefore its own seed.
SAVE_EVERY = 32  # requests per generate call; results are appended to the store after each call
DEGENERATE_LETTER = "degenerate letter (word salad)"
ATTEMPT_PREFIX = "attempt="
MAX_LETTER_ATTEMPTS = 3  # the first letter plus at most two replacements
OUTCOME_REWRITTEN = "rewritten"  # summary outcome: a degenerate letter was replaced by a good one
# A revision cut off by the length limit (a runaway that never stops: four Llama revisions in the full
# run, about 24,000 words each) is written again with a new seed (JD 2026-11-18): "...|attempt=2". The
# cut-off try stays in the store (status truncated). Same number of tries as for letters.
MAX_REVISION_ATTEMPTS = 3
PHASE_DRAFT, PHASE_EDIT, PHASE_REVISE = "draft", "edit", "revise"
ALL_PHASES = (PHASE_DRAFT, PHASE_EDIT, PHASE_REVISE)

FINISH_OK = "stop"
FINISH_TRUNCATED = "length"
STATUS_OK = "ok"
STATUS_TRUNCATED = "truncated"
STATUS_FAILED = "failed"
SEED_BYTES = 8
SEED_MODULUS = 2**31 - 1  # vLLM accepts any non-negative int; keep it in signed 32-bit range
LETTER_PARSE_FAILURE = "letter parse error"
OUTCOME_REPARSED = "reparsed"  # summary outcome: a stored rejected letter now parses

EXIT_FAILURES = 1


class Backend(Protocol):
    """Anything that turns a batch of requests into results, one per request, in order."""

    def generate(self, requests: list[ChatRequest]) -> list[ChatResult]:
        """Run every request and return one result per request, in the same order."""
        ...


# ---------------------------------------------------------------------------- config


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling parameters sent with every request. ``None`` means "not set"."""

    temperature: float | None = None  # None: not sent, provider default
    top_p: float | None = None
    seed: int | None = None  # base seed; each request gets request_seed(seed, request_id)
    max_tokens: int | None = None  # None = the model's full output limit
    # Added 2026-11-18 (JD: Qwen3.8-27B uses Qwen's recommended thinking-off settings).
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None


@dataclass(frozen=True)
class EditorConfig:
    """A fixed editor model that writes every editor letter (JD 2026-11-17: Qwen3.8-27B)."""

    model: str
    sampling: SamplingConfig
    backend_factory: str  # "module.path:callable"; called as callable(model, **backend_args)
    backend_args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineConfig:
    """Everything one run needs, read from a TOML file by ``load_config``."""

    model: str
    store_path: Path
    target_word_fraction: float  # Part One target, as a fraction of the story's words
    paragraph_window: float  # largest distance from the target for a cut at a paragraph break
    sampling: SamplingConfig
    mismatched_letters: bool
    donor_seed: int
    backend_factory: str  # "module.path:callable"; called as callable(model, **backend_args)
    backend_args: dict[str, Any] = field(default_factory=dict)
    # Give the craft, creativity and meaning editors the author's note too (the
    # author's-aims editor always gets it). Off by default (JD 2026-11-17).
    editors_see_author_note: bool = False
    # CSV (story_key, prompt_group): a story never gets mismatched letters from its own
    # group. None = only the story itself is excluded. See swf/donors.py.
    donor_groups_path: Path | None = None
    # None: the author model also writes the editor letters. Otherwise this model does.
    editor: EditorConfig | None = None
    # Diagnosis option (2026-11-18, off by default): repeat the "make real revisions" request at the
    # very end of every revision prompt, after the note or letter (swf.prompts END_REMINDER_*).
    revision_reminder_at_end: bool = False


_TOP_LEVEL_KEYS = {
    "model",
    "store_path",
    "target_word_fraction",
    "paragraph_window",
    "mismatched_letters",
    "donor_seed",
}
_OPTIONAL_TOP_LEVEL_KEYS = {"editors_see_author_note", "donor_groups_path", "revision_reminder_at_end"}
_SAMPLING_KEYS = {
    "temperature",
    "top_p",
    "seed",
    "max_tokens",
    "top_k",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
}
_BACKEND_KEYS = {"factory", "args"}
_EDITOR_KEYS = {"model", "sampling", "backend"}


def _check_keys(table: dict[str, Any], allowed: set[str], required: set[str], where: str) -> None:
    unknown = table.keys() - allowed
    missing = required - table.keys()
    if unknown or missing:
        raise ValueError(f"config [{where}]: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")


def load_config(path: Path) -> PipelineConfig:
    """Read a run config from TOML. Unknown or missing keys are errors.

    Required: ``model``, ``store_path``, ``target_word_fraction``, ``paragraph_window``, ``mismatched_letters``,
    ``donor_seed``, ``[sampling]`` (``temperature``/``top_p`` optional: omitted = not sent), and
    ``[backend]`` with ``factory``. Optional: ``sampling.seed``, ``sampling.max_tokens``
    (omit for the model's full output limit), ``[backend.args]``,
    ``editors_see_author_note`` (default false), ``donor_groups_path`` (default none),
    ``[editor]`` with ``model``, ``[editor.sampling]`` and ``[editor.backend]`` (a fixed
    editor model; without it the author model writes the letters).

    Args:
        path: TOML file.

    Returns:
        The parsed config.

    Raises:
        ValueError: On unknown or missing keys.
    """
    with open(path, "rb") as handle:
        raw = tomllib.load(handle)
    _check_keys(
        raw,
        _TOP_LEVEL_KEYS | _OPTIONAL_TOP_LEVEL_KEYS | {"sampling", "backend", "editor"},
        _TOP_LEVEL_KEYS | {"sampling", "backend"},
        "top level",
    )
    _check_keys(raw["sampling"], _SAMPLING_KEYS, set(), "sampling")
    _check_keys(raw["backend"], _BACKEND_KEYS, {"factory"}, "backend")
    editor = None
    if "editor" in raw:
        _check_keys(raw["editor"], _EDITOR_KEYS, _EDITOR_KEYS, "editor")
        _check_keys(raw["editor"]["sampling"], _SAMPLING_KEYS, set(), "editor.sampling")
        _check_keys(raw["editor"]["backend"], _BACKEND_KEYS, {"factory"}, "editor.backend")
        editor = EditorConfig(
            model=raw["editor"]["model"],
            sampling=SamplingConfig(**raw["editor"]["sampling"]),
            backend_factory=raw["editor"]["backend"]["factory"],
            backend_args=dict(raw["editor"]["backend"].get("args", {})),
        )
    return PipelineConfig(
        model=raw["model"],
        store_path=Path(raw["store_path"]),
        target_word_fraction=float(raw["target_word_fraction"]),
        paragraph_window=float(raw["paragraph_window"]),
        sampling=SamplingConfig(**raw["sampling"]),
        mismatched_letters=bool(raw["mismatched_letters"]),
        donor_seed=int(raw["donor_seed"]),
        backend_factory=raw["backend"]["factory"],
        backend_args=dict(raw["backend"].get("args", {})),
        editors_see_author_note=bool(raw.get("editors_see_author_note", False)),
        revision_reminder_at_end=bool(raw.get("revision_reminder_at_end", False)),
        donor_groups_path=Path(raw["donor_groups_path"]) if "donor_groups_path" in raw else None,
        editor=editor,
    )


def _build_backend(factory_path: str, model: str, args: dict[str, Any]) -> Backend:
    module_name, _, attribute = factory_path.partition(":")
    if not attribute:
        raise ValueError(f"backend factory must look like 'module:callable', got {factory_path!r}")
    factory = getattr(importlib.import_module(module_name), attribute)
    return factory(model, **args)


def make_backend(config: PipelineConfig) -> Backend:
    """The author model's backend: ``config.backend_factory`` called with the model and args."""
    return _build_backend(config.backend_factory, config.model, config.backend_args)


def make_editor_backend(config: PipelineConfig) -> Backend:
    """The fixed editor's backend. Raises if the config has no ``[editor]``."""
    if config.editor is None:
        raise ValueError("the config has no [editor] section")
    return _build_backend(config.editor.backend_factory, config.editor.model, config.editor.backend_args)


# ---------------------------------------------------------------------------- store


def _request_from_dict(data: dict[str, Any]) -> ChatRequest:
    return ChatRequest(**data)


class ResultStore:
    """Append-only JSONL store of pipeline records, keyed by request id."""

    def __init__(self, path: Path) -> None:
        """Open the store, loading any records already in ``path``.

        Raises:
            ValueError: On an unreadable line or a duplicate request id.
        """
        self.path = path
        self.records: dict[str, dict[str, Any]] = {}
        if path.exists():
            with open(path, encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{path}:{line_number} is not valid JSON (interrupted write?)") from error
                    request_id = record["request_id"]
                    if request_id in self.records:
                        raise ValueError(f"{path}:{line_number} duplicates request id {request_id!r}")
                    self.records[request_id] = record

    def append(self, record: dict[str, Any]) -> None:
        """Write one record and flush it to disk before returning."""
        request_id = record["request_id"]
        if request_id in self.records:
            raise ValueError(f"request id {request_id!r} is already stored")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.records[request_id] = record


# ---------------------------------------------------------------------------- summary


@dataclass
class Summary:
    """Counts per stage, plus every failure and skip with its reason."""

    counts: dict[str, Counter] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def add(self, stage: str, outcome: str, detail: str | None = None) -> None:
        """Count one outcome ("ok", "truncated", "failed", "skipped", "cached", "reparsed") for a stage."""
        self.counts.setdefault(stage, Counter())[outcome] += 1
        if detail is not None:
            self.problems.append(f"{stage} {outcome}: {detail}")

    def resolve(self, stage: str, outcome: str, request_id: str) -> None:
        """Withdraw one counted problem for a request that was recovered (e.g. a re-parsed letter)."""
        prefix = f"{stage} {outcome}: {request_id}:"
        matches = [p for p in self.problems if p.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"expected one {outcome!r} problem for {request_id}, found {len(matches)}")
        self.problems.remove(matches[0])
        self.counts[stage][outcome] -= 1

    @property
    def n_problems(self) -> int:
        """Number of truncated, failed or skipped jobs (including cached failures)."""
        return len(self.problems)

    def render(self) -> str:
        """Human-readable table of outcomes and the list of problems."""
        outcomes = (
            "ok",
            "truncated",
            "failed",
            "skipped",
            "cached",
            OUTCOME_REPARSED,
            OUTCOME_REWRITTEN,
            OUTCOME_DEFERRED,
        )
        lines = ["stage            " + "".join(f"{name:>10}" for name in outcomes)]
        for stage, counter in self.counts.items():
            lines.append(f"{stage:<17}" + "".join(f"{counter[name]:>10}" for name in outcomes))
        if self.problems:
            lines.append(f"!!! {self.n_problems} PROBLEM(S): truncated, failed or skipped jobs:")
            lines.extend(f"!!!   {problem}" for problem in self.problems)
        else:
            lines.append("No truncated, failed or skipped jobs.")
        return "\n".join(lines)


# ---------------------------------------------------------------------------- stages


@dataclass(frozen=True)
class Job:
    """One request plus what the pipeline needs to file and check its result."""

    request: ChatRequest
    stage: str
    story_key: str
    donor_story_key: str | None = None
    lens: Lens | None = None
    checks: Callable[[str], dict[str, Any]] | None = None  # extra checks on the output text; may raise
    role: str = ROLE_AUTHOR  # ROLE_AUTHOR or ROLE_EDITOR: which model wrote it


def request_id(
    story_key: str,
    model: str,
    stage: str,
    donor_story_key: str | None = None,
    editor_model: str | None = None,
    attempt: int = 1,
) -> str:
    """Deterministic request id:
    "<story>|<author model>|<stage>[|donor=<story>][|attempt=<n>][|editor=<model>]".
    Attempt 1 (the first letter) has no attempt part, so ids from before 2026-11-18 are unchanged."""
    parts = [story_key, model, stage]
    if donor_story_key is not None:
        parts.append(DONOR_PREFIX + donor_story_key)
    if attempt != 1:
        if attempt < 1:
            raise ValueError(f"attempt must be >= 1, got {attempt}")
        parts.append(f"{ATTEMPT_PREFIX}{attempt}")
    if editor_model is not None:
        parts.append(EDITOR_PREFIX + editor_model)
    return ID_SEPARATOR.join(parts)


def attempt_of(rid: str) -> int:
    """The attempt number in a request id (1 when the id has no attempt part)."""
    for part in rid.split(ID_SEPARATOR):
        if part.startswith(ATTEMPT_PREFIX):
            return int(part[len(ATTEMPT_PREFIX) :])
    return 1


def request_seed(base_seed: int, rid: str) -> int:
    """A per-request seed: reproducible from (base seed, request id), different for every request.

    One shared seed would make every condition draw the same random numbers; deriving the
    seed from the request id keeps runs reproducible while the requests sample independently.
    """
    digest = hashlib.sha256(f"{base_seed}{ID_SEPARATOR}{rid}".encode()).digest()
    return int.from_bytes(digest[:SEED_BYTES], "big") % SEED_MODULUS


def _make_request(rid: str, prompt: Prompt, sampling: SamplingConfig) -> ChatRequest:
    return ChatRequest(
        request_id=rid,
        system=prompt.system,
        user=prompt.user,
        temperature=sampling.temperature,
        top_p=sampling.top_p,
        seed=None if sampling.seed is None else request_seed(sampling.seed, rid),
        max_tokens=sampling.max_tokens,
        top_k=sampling.top_k,
        min_p=sampling.min_p,
        presence_penalty=sampling.presence_penalty,
        repetition_penalty=sampling.repetition_penalty,
    )


class DegenerateLetterError(ValueError):
    """An editor answer that turned into word salad (swf.degeneration.is_degenerate)."""


def is_degenerate_letter_record(record: dict[str, Any]) -> bool:
    """True if this stored editor record must be replaced: rejected as word salad when written,
    or (records written before 2026-11-18) accepted then but word salad by today's test."""
    reason = record["failure_reason"] or ""
    if reason.startswith(DEGENERATE_LETTER):
        return True
    # Older records: accepted, or rejected only for parsing, before the word-salad test ran first.
    judged_by_text = record["status"] == STATUS_OK or reason.startswith(LETTER_PARSE_FAILURE)
    return judged_by_text and is_degenerate(record["result"]["text"])


def _classify(result: ChatResult) -> tuple[str, str | None]:
    if result.finish_reason == FINISH_TRUNCATED:
        return STATUS_TRUNCATED, f"finish_reason={FINISH_TRUNCATED!r}: output cut off by the length limit"
    if result.finish_reason != FINISH_OK:
        return STATUS_FAILED, f"unexpected finish_reason {result.finish_reason!r}"
    if not result.text.strip():
        return STATUS_FAILED, "empty output"
    return STATUS_OK, None


def _build_record(job: Job, result: ChatResult) -> dict[str, Any]:
    status, reason = _classify(result)
    checks: dict[str, Any] = {}
    if status == STATUS_OK and job.checks is not None:
        try:
            checks = job.checks(result.text)
        except DegenerateLetterError as error:
            status, reason = STATUS_FAILED, f"{DEGENERATE_LETTER}: {error}"
        except LetterParseError as error:
            status, reason = STATUS_FAILED, f"{LETTER_PARSE_FAILURE}: {error}"
    return {
        "request_id": job.request.request_id,
        "stage": job.stage,
        "story_key": job.story_key,
        "donor_story_key": job.donor_story_key,
        "lens": job.lens.value if job.lens else None,
        "role": job.role,
        "status": status,
        "failure_reason": reason,
        "checks": checks,
        "result": asdict(result),
    }


def _check_result(stage_name: str, job: Job, result: ChatResult) -> None:
    if result.request_id != job.request.request_id or result.request != job.request:
        raise ValueError(f"{stage_name}: result {result.request_id!r} does not match its request")


def run_stage(
    stage_name: str,
    jobs: list[Job],
    backend: Backend | None,
    store: ResultStore,
    summary: Summary,
    run: bool = True,
) -> dict:
    """Run every job not yet stored in one ``generate`` call; return all stored records by request id.

    Args:
        stage_name: Label used only for error messages.
        jobs: The stage's jobs, across all stories.
        backend: Model backend (may be None when ``run`` is False).
        run: False when the stage's phase is not being run now: stored records are still
            returned, and jobs without one are counted as deferred (not a problem).
        store: Result store (read for cached records, appended with new ones).
        summary: Updated with one outcome per job.

    Returns:
        Record for every job, keyed by request id.

    Raises:
        ValueError: If a stored request differs from the one built now, or the backend
            returns the wrong number of results, ids in the wrong order, or altered requests.
    """
    pending: list[Job] = []
    for job in jobs:
        stored = store.records.get(job.request.request_id)
        if stored is None:
            pending.append(job)
            continue
        if _request_from_dict(stored["result"]["request"]) != job.request:
            raise ValueError(
                f"stored request {job.request.request_id!r} differs from the one built now "
                "(prompt or sampling changed?); use a new store_path"
            )
        summary.add(job.stage, "cached")
    if pending and not run:
        for job in pending:
            summary.add(job.stage, OUTCOME_DEFERRED)
        pending = []
    if pending:
        if backend is None:
            raise ValueError(f"{stage_name}: jobs to run but no backend")
        # Send and save in chunks (2026-11-18, full run): a job that hits its time limit loses at
        # most one chunk, and partial results can be uploaded while the stage is still running.
        for start in range(0, len(pending), SAVE_EVERY):
            chunk = pending[start : start + SAVE_EVERY]
            requests = [job.request for job in chunk]
            try:
                results = backend.generate(requests)
            except BatchGenerationError as error:
                # Save the requests that did finish, so a rerun does not pay for them again; then stop.
                for job in chunk:
                    completed = error.completed.get(job.request.request_id)
                    if completed is not None:
                        _check_result(stage_name, job, completed)
                        store.append(_build_record(job, completed))
                raise
            if len(results) != len(requests):
                raise ValueError(f"{stage_name}: backend returned {len(results)} results for {len(requests)} requests")
            for job, result in zip(chunk, results, strict=True):
                _check_result(stage_name, job, result)
                store.append(_build_record(job, result))
    pending_ids = {job.request.request_id for job in pending}
    records = {
        job.request.request_id: store.records[job.request.request_id]
        for job in jobs
        if job.request.request_id in store.records
    }
    for job in jobs:
        record = records.get(job.request.request_id)
        if record is None:
            continue  # deferred
        if record["status"] != STATUS_OK:
            summary.add(job.stage, record["status"], f"{job.request.request_id}: {record['failure_reason']}")
        elif job.request.request_id not in pending_ids:
            continue  # cached ok records were already counted as "cached"
        else:
            summary.add(job.stage, STATUS_OK)
    return records


def _ok_text(records: dict, rid: str) -> str | None:
    record = records.get(rid)
    if record is None or record["status"] != STATUS_OK:
        return None
    return record["result"]["text"]


def _editor_checks(lens: Lens, part_one: str, draft: str) -> Callable[[str], dict[str, Any]]:
    def checks(text: str) -> dict[str, Any]:
        # Word salad first: a degenerate answer is discarded and rewritten, whether or not it parses.
        if is_degenerate(text):
            raise DegenerateLetterError(degeneration_scores(text))
        letter = extract_letter(text)
        headings = check_letter_headings(letter, lens)
        story = part_one + PARAGRAPH_SEP + draft
        return {
            "letter": letter,
            "letter_headings": {**asdict(headings), "ok": headings.ok},
            "letter_quotations_in_story": [asdict(q) for q in check_quotations(letter, story)],
            "letter_quotations_in_part_two": [asdict(q) for q in check_quotations(letter, draft)],
            "all_quotations_in_story": [asdict(q) for q in check_quotations(text, story)],
        }

    return checks


def _revision_checks(draft: str) -> Callable[[str], dict[str, Any]]:
    def checks(text: str) -> dict[str, Any]:
        return {"length": asdict(check_revision_length(draft, text)), "declined": is_declined_revision(draft, text)}

    return checks


def run_pipeline(
    stories: list[Story],
    backend: Backend | None,
    config: PipelineConfig,
    store: ResultStore | None = None,
    editor_backend: Backend | None = None,
    phases: tuple[str, ...] = ALL_PHASES,
) -> Summary:
    """Run the stages of the chosen phases for one author model over ``stories``.

    Phases: "draft" (P0 continuation, P1 author's note; author model), "edit" (the four editor
    letters; the fixed editor model if the config has ``[editor]``, else the author model),
    "revise" (R1, R2–R5, R2x–R5x; author model). Phases not run still read their stored
    records, so a run can be split across machines (e.g. API author on Spark, editor on mll).

    Args:
        stories: Stories to process (their keys must be distinct).
        backend: Author model backend (None if neither "draft" nor "revise" is run).
        config: Run config (model ids, sampling, mismatched-letter settings).
        store: Result store; opened from ``config.store_path`` if not given.
        editor_backend: Fixed editor backend (required if the config has ``[editor]`` and
            "edit" is run).
        phases: Which phases to run now.

    Returns:
        Outcome counts per stage and the list of problems.
    """
    unknown = set(phases) - set(ALL_PHASES)
    if unknown:
        raise ValueError(f"unknown phases {sorted(unknown)}; choose from {ALL_PHASES}")
    run_draft, run_edit, run_revise = (phase in phases for phase in ALL_PHASES)
    editor = config.editor
    if (run_draft or run_revise) and backend is None:
        raise ValueError("the draft and revise phases need the author backend")
    if run_edit and editor is not None and editor_backend is None:
        raise ValueError("the config has a fixed [editor]; pass editor_backend to run the edit phase")
    letters_backend = editor_backend if editor is not None else backend
    letters_sampling = editor.sampling if editor is not None else config.sampling
    letters_role = ROLE_EDITOR if editor is not None else ROLE_AUTHOR
    editor_model = editor.model if editor is not None else None
    store = store if store is not None else ResultStore(config.store_path)
    summary = Summary()
    model, sampling = config.model, config.sampling
    by_key = {story.key: story for story in stories}
    if len(by_key) != len(stories):
        raise ValueError("duplicate story keys in the run")

    editor_stages, matched_stages, mismatched_stages = stage_names(config.editors_see_author_note)

    def rid(story: Story, stage: str, donor: str | None = None) -> str:
        return request_id(story.key, model, stage, donor)

    def editor_rid(story: Story, stage: str, attempt: int = 1) -> str:
        return request_id(story.key, model, stage, editor_model=editor_model, attempt=attempt)

    def skip(stage: str, story: Story, reason: str) -> None:
        summary.add(stage, "skipped", f"{story.key}: {reason}")

    # P0: continuation.
    jobs = [
        Job(
            _make_request(
                rid(story, STAGE_CONTINUATION),
                continuation_prompt(story.part_one, word_count(story.human_part_two)),
                sampling,
            ),
            STAGE_CONTINUATION,
            story.key,
        )
        for story in stories
    ]
    records = run_stage(STAGE_CONTINUATION, jobs, backend, store, summary, run=run_draft)
    drafts = {s.key: t for s in stories if (t := _ok_text(records, rid(s, STAGE_CONTINUATION))) is not None}

    # P1: author's note.
    jobs = []
    for story in stories:
        if story.key not in drafts:
            if run_draft or rid(story, STAGE_CONTINUATION) in store.records:
                skip(STAGE_AUTHOR_NOTE, story, "no usable draft")
            else:
                summary.add(STAGE_AUTHOR_NOTE, OUTCOME_DEFERRED)  # the draft phase has not run yet
            continue
        prompt = author_note_prompt(story.part_one, drafts[story.key])
        jobs.append(Job(_make_request(rid(story, STAGE_AUTHOR_NOTE), prompt, sampling), STAGE_AUTHOR_NOTE, story.key))
    records = run_stage(STAGE_AUTHOR_NOTE, jobs, backend, store, summary, run=run_draft)
    notes = {s.key: t for s in stories if (t := _ok_text(records, rid(s, STAGE_AUTHOR_NOTE))) is not None}

    # Editors: four lenses, one generate call.
    jobs = []
    for story in stories:
        for lens in LENS_ORDER:
            stage = editor_stages[lens]
            sees_note = lens is Lens.AUTHOR_NOTE or config.editors_see_author_note
            if story.key not in drafts:
                skip(stage, story, "no usable draft")
                continue
            if sees_note and story.key not in notes:
                skip(stage, story, "no usable author's note")
                continue
            draft = drafts[story.key]
            note = notes[story.key] if sees_note else None
            prompt = editor_prompt(lens, story.part_one, draft, note)
            request = _make_request(editor_rid(story, stage), prompt, letters_sampling)
            checks = _editor_checks(lens, story.part_one, draft)
            jobs.append(Job(request, stage, story.key, lens=lens, checks=checks, role=letters_role))
    records = run_stage("editors", jobs, letters_backend, store, summary, run=run_edit)
    # Word-salad letters are discarded and written again (JD 2026-11-18): attempt 2, then 3.
    job_of = {(job.story_key, job.lens): job for job in jobs}
    story_of = {story.key: story for story in stories}

    def attempt_job(job: Job, attempt: int) -> Job:
        new_rid = editor_rid(story_of[job.story_key], job.stage, attempt)
        seed = None if letters_sampling.seed is None else request_seed(letters_sampling.seed, new_rid)
        return replace(job, request=replace(job.request, request_id=new_rid, seed=seed))

    for attempt in range(2, MAX_LETTER_ATTEMPTS + 1):
        retries = []
        for job in job_of.values():
            previous = store.records.get(attempt_job(job, attempt - 1).request.request_id)
            if previous is not None and is_degenerate_letter_record(previous):
                retries.append(attempt_job(job, attempt))
        if not retries:
            break
        run_stage(f"editors (attempt {attempt})", retries, letters_backend, store, summary, run=run_edit)

    letters: dict[tuple[str, Lens], str] = {}
    letters_not_yet_written: set[tuple[str, Lens]] = set()  # edit phase not run, nothing stored
    for story in stories:
        for lens in LENS_ORDER:
            job = job_of.get((story.key, lens))
            if job is None:
                continue  # skipped above (no draft or no note)
            stage = editor_stages[lens]
            tries = []  # stored attempts, in order, up to and including the first usable one
            for attempt in range(1, MAX_LETTER_ATTEMPTS + 1):
                record = store.records.get(editor_rid(story, stage, attempt))
                if record is None:
                    break
                tries.append(record)
                if not is_degenerate_letter_record(record):
                    break
            if not tries:
                if not run_edit:
                    letters_not_yet_written.add((story.key, lens))
                continue
            record = tries[-1]
            if is_degenerate_letter_record(record):
                # Every stored try is word salad: a later edit phase may still write the next try;
                # after MAX_LETTER_ATTEMPTS the failures stay counted as problems.
                if not run_edit and len(tries) < MAX_LETTER_ATTEMPTS:
                    letters_not_yet_written.add((story.key, lens))
                continue
            if record["status"] == STATUS_OK:
                letters[(story.key, lens)] = record["checks"]["letter"]
            elif (record["failure_reason"] or "").startswith(LETTER_PARSE_FAILURE):
                # A stored answer the parser rejected: try the current parser on the stored
                # text, so loosening the parser does not require paying for the call again.
                # The store keeps the original failure; the summary counts the recovery.
                try:
                    checks = _editor_checks(lens, story.part_one, drafts[story.key])(record["result"]["text"])
                except (LetterParseError, DegenerateLetterError):
                    continue
                letters[(story.key, lens)] = checks["letter"]
                summary.resolve(stage, record["status"], record["request_id"])
                summary.add(stage, OUTCOME_REPARSED)  # counted, not a problem
            if (story.key, lens) in letters:
                # Only now that a usable letter exists do the discarded tries stop counting as problems.
                for discarded in tries[:-1]:
                    if discarded["status"] != STATUS_OK:
                        summary.resolve(stage, discarded["status"], discarded["request_id"])
                    summary.add(stage, OUTCOME_REWRITTEN)  # counted, not a problem

    # Revisions: R1, R2–R5 and (optionally) R2x–R5x, one generate call.
    donors: dict[str, str] = {}
    if config.mismatched_letters:
        groups = load_groups(config.donor_groups_path) if config.donor_groups_path else None
        donors = assign_donors(list(by_key), config.donor_seed, groups)
    jobs = []
    for story in stories:
        stages = [STAGE_SELF_REVISION, *matched_stages.values()]
        if config.mismatched_letters:
            stages += list(mismatched_stages.values())
        if story.key not in drafts:
            for stage in stages:
                if run_revise:
                    skip(stage, story, "no usable draft")
                else:
                    summary.add(stage, OUTCOME_DEFERRED)  # revise phase not run now
            continue
        draft = drafts[story.key]
        n_draft_words = word_count(draft)
        checks = _revision_checks(draft)
        if story.key in notes:
            prompt = self_revision_prompt(
                story.part_one, draft, notes[story.key], n_draft_words, reminder_at_end=config.revision_reminder_at_end
            )
            request = _make_request(rid(story, STAGE_SELF_REVISION), prompt, sampling)
            jobs.append(Job(request, STAGE_SELF_REVISION, story.key, checks=checks))
        else:
            skip(STAGE_SELF_REVISION, story, "no usable author's note")
        for lens in LENS_ORDER:
            letter_sources = [(matched_stages[lens], story.key, None)]
            if config.mismatched_letters:
                donor = donors[story.key]
                letter_sources.append((mismatched_stages[lens], donor, donor))
            for stage, letter_story, donor in letter_sources:
                letter = letters.get((letter_story, lens))
                if letter is None:
                    if (letter_story, lens) in letters_not_yet_written:
                        summary.add(stage, OUTCOME_DEFERRED)  # its letter comes from a later edit phase
                    else:
                        skip(stage, story, f"no usable {lens.value} letter for {letter_story}")
                    continue
                prompt = letter_revision_prompt(
                    story.part_one, draft, letter, n_draft_words, reminder_at_end=config.revision_reminder_at_end
                )
                request = _make_request(rid(story, stage, donor), prompt, sampling)
                jobs.append(Job(request, stage, story.key, donor_story_key=donor, lens=lens, checks=checks))
    run_stage("revisions", jobs, backend, store, summary, run=run_revise)

    def revision_attempt_job(job: Job, attempt: int) -> Job:
        new_rid = request_id(job.story_key, model, job.stage, job.donor_story_key, attempt=attempt)
        seed = None if sampling.seed is None else request_seed(sampling.seed, new_rid)
        return replace(job, request=replace(job.request, request_id=new_rid, seed=seed))

    for attempt in range(2, MAX_REVISION_ATTEMPTS + 1):
        retries = []
        for job in jobs:
            previous = store.records.get(revision_attempt_job(job, attempt - 1).request.request_id)
            if previous is not None and previous["status"] == STATUS_TRUNCATED:
                retries.append(revision_attempt_job(job, attempt))
        if not retries:
            break
        run_stage(f"revisions (attempt {attempt})", retries, backend, store, summary, run=run_revise)
    for job in jobs:
        tries = []  # stored attempts, in order, up to and including the first that was not cut off
        for attempt in range(1, MAX_REVISION_ATTEMPTS + 1):
            record = store.records.get(revision_attempt_job(job, attempt).request.request_id)
            if record is None:
                break
            tries.append(record)
            if record["status"] != STATUS_TRUNCATED:
                break
        if tries and tries[-1]["status"] == STATUS_OK:
            # Only once a usable revision exists do the cut-off tries stop counting as problems.
            for discarded in tries[:-1]:
                summary.resolve(job.stage, discarded["status"], discarded["request_id"])
                summary.add(job.stage, OUTCOME_REWRITTEN)  # counted, not a problem
    return summary


# ---------------------------------------------------------------------------- fake backend


class FakeBackend:
    """Deterministic backend for tests and dry runs. It never calls a model.

    The output depends only on the request, so reruns give identical results.
    """

    def __init__(
        self,
        model: str,
        truncate_ids: frozenset[str] = frozenset(),
        no_letter_ids: frozenset[str] = frozenset(),
        crash_on_stage: str | None = None,
        salad_ids: frozenset[str] = frozenset(),
    ) -> None:
        """Create the backend.

        Args:
            model: Model id written into every result.
            truncate_ids: Request ids answered with ``finish_reason="length"``.
            no_letter_ids: Editor request ids answered without a LETTER heading.
            crash_on_stage: If a batch contains a request of this stage, raise RuntimeError.
            salad_ids: Request ids answered with word salad (no function words).
        """
        self.model = model
        self.truncate_ids = truncate_ids
        self.no_letter_ids = no_letter_ids
        self.crash_on_stage = crash_on_stage
        self.salad_ids = salad_ids
        self.calls: list[list[str]] = []

    @staticmethod
    def stage_of(request: ChatRequest) -> str:
        """Return the stage part of a request id."""
        return FakeBackend.stage_of_id(request.request_id)

    @staticmethod
    def stage_of_id(rid: str) -> str:
        """Return the stage part of a request id string."""
        return rid.split(ID_SEPARATOR)[2]

    @staticmethod
    def _section(user: str, header: str) -> str:
        """Text after ``header`` up to the next blank line."""
        tail = user.split(header, 1)[1]
        return tail.split("\n\n")[0].strip()

    def _text(self, request: ChatRequest) -> str:
        if request.request_id in self.salad_ids:
            return " ".join(f"Pregnancy{i} SiderPointer Schoolindirizzo" for i in range(120))
        stage = self.stage_of(request)
        if stage == STAGE_CONTINUATION:
            return f"Draft for {request.request_id} went on. It ended quietly."
        if stage == STAGE_AUTHOR_NOTE:
            return "## What the story is about\nA fake story.\n## What I was trying to do\n1. a\n2. b\n3. c"
        if stage.startswith("E_"):
            draft = self._section(request.user, "PART TWO (draft):\n")
            quote = " ".join(draft.split()[:4])
            lens = Lens(stage.removeprefix("E_").removesuffix(SEES_NOTE_SUFFIX))
            headings = "\n".join(f"{heading}\nText «{quote}»." for heading in REQUIRED_LETTER_HEADINGS[lens])
            if request.request_id in self.no_letter_ids:
                return f"NOTES\nSome notes.\n{headings}"
            return f"NOTES\nSome notes about «{quote}» and «not in the story».\n\nLETTER\n{headings}"
        draft = self._section(request.user, "PART TWO (your draft):\n")
        return f"{draft} Revised in stage {stage}."  # differs per condition, like a real model

    def generate(self, requests: list[ChatRequest]) -> list[ChatResult]:
        """Return one deterministic result per request."""
        self.calls.append([request.request_id for request in requests])
        if self.crash_on_stage is not None and any(self.stage_of(r) == self.crash_on_stage for r in requests):
            raise RuntimeError(f"simulated crash during stage {self.crash_on_stage}")
        return [
            ChatResult(
                request_id=request.request_id,
                model=self.model,
                text=self._text(request),
                reasoning=None,
                finish_reason=FINISH_TRUNCATED if request.request_id in self.truncate_ids else FINISH_OK,
                prompt_tokens=word_count((request.system or "") + " " + request.user),
                completion_tokens=word_count(self._text(request)),
                request=request,
                backend="fake",
                # What a real (OpenAI-compatible) backend records: the sampling parameters it sent.
                extra={
                    "sent_params": {
                        k: v
                        for k, v in (
                            ("temperature", request.temperature),
                            ("top_p", request.top_p),
                            ("seed", request.seed),
                            ("presence_penalty", request.presence_penalty),
                            ("extra_body", vllm_extra_body(None, request)),
                        )
                        if v is not None
                    }
                },
            )
            for request in requests
        ]


# ---------------------------------------------------------------------------- CLI


def select_stories(stories: list[Story], split: str | None, first_n: int | None, keys: list[str] | None) -> list:
    """Pick the run's stories: the first N of one split, or an explicit list of keys.

    Raises:
        ValueError: If both or neither selection is given, or a key is unknown.
    """
    if (keys is not None) == (split is not None):
        raise ValueError("give either --split (with optional --first-n) or --story-keys, not both")
    if keys is not None:
        by_key = {story.key: story for story in stories}
        unknown = [key for key in keys if key not in by_key]
        if unknown:
            raise ValueError(f"unknown story keys: {unknown}")
        return [by_key[key] for key in keys]
    chosen = [story for story in stories if story.key.startswith(f"{split}/")]
    return chosen if first_n is None else chosen[:first_n]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a non-zero exit code if any job was truncated, failed or skipped."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="TOML run config")
    parser.add_argument("--split", choices=TMAS_SPLITS, help="take stories from this TMAS split")
    parser.add_argument("--first-n", type=int, help="only the first N stories of --split")
    parser.add_argument("--story-keys", help="comma-separated story keys, e.g. test/example_000,test/example_004")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--editors-see-author-note",
        action="store_true",
        help="also give the author's note to the craft, creativity and meaning editors "
        "(the author's-aims editor always gets it); overrides the config",
    )
    parser.add_argument(
        "--base-url",
        help="vLLM server address, overriding backend.args.base_url in the config (the mll job "
        "starts its server on a port derived from the job id and passes it here)",
    )
    parser.add_argument(
        "--editor-base-url",
        help="the fixed editor's vLLM server address, overriding editor.backend.args.base_url",
    )
    parser.add_argument(
        "--phases",
        default=",".join(ALL_PHASES),
        help="comma-separated phases to run now: draft (P0, P1), edit (letters), revise (R1-R5x); "
        "default all. Phases not run reuse stored records.",
    )
    args = parser.parse_args(argv)
    if args.first_n is not None and args.split is None:
        parser.error("--first-n needs --split")
    phases = tuple(p.strip() for p in args.phases.split(",") if p.strip())
    if not phases or set(phases) - set(ALL_PHASES):
        parser.error(f"--phases must be a comma-separated subset of {','.join(ALL_PHASES)}")

    config = load_config(args.config)
    if args.editors_see_author_note:
        config = dataclasses.replace(config, editors_see_author_note=True)
    if args.base_url:
        if "base_url" not in config.backend_args:
            parser.error("--base-url given, but the config's backend has no base_url (not a vLLM model)")
        config = dataclasses.replace(config, backend_args={**config.backend_args, "base_url": args.base_url})
    if args.editor_base_url:
        if config.editor is None or "base_url" not in config.editor.backend_args:
            parser.error("--editor-base-url given, but the config has no [editor] with a base_url")
        editor = dataclasses.replace(
            config.editor, backend_args={**config.editor.backend_args, "base_url": args.editor_base_url}
        )
        config = dataclasses.replace(config, editor=editor)
    keys = args.story_keys.split(",") if args.story_keys else None
    stories = select_stories(
        load_tmas(
            target_word_fraction=config.target_word_fraction,
            paragraph_window=config.paragraph_window,
            data_dir=args.data_dir,
        ),
        args.split,
        args.first_n,
        keys,
    )
    print(
        f"model={config.model} stories={len(stories)} store={config.store_path} "
        f"editors_see_author_note={config.editors_see_author_note} "
        f"base_url={config.backend_args.get('base_url')} phases={','.join(phases)} "
        f"editor={config.editor.model if config.editor else '(author)'} "
        f"editor_base_url={config.editor.backend_args.get('base_url') if config.editor else None}",
        flush=True,
    )
    # Build only the backends the chosen phases use (an API author's key is not needed on the
    # machine that runs only the edit phase, and vice versa).
    needs_author = PHASE_DRAFT in phases or PHASE_REVISE in phases or (PHASE_EDIT in phases and config.editor is None)
    backend = make_backend(config) if needs_author else None
    editor_backend = make_editor_backend(config) if PHASE_EDIT in phases and config.editor else None
    summary = run_pipeline(stories, backend, config, editor_backend=editor_backend, phases=phases)
    print(summary.render(), flush=True)
    return EXIT_FAILURES if summary.n_problems else 0


if __name__ == "__main__":
    sys.exit(main())
