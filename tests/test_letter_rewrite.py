"""A word-salad editor letter is discarded and written again (JD 2026-11-18)."""

import json
from pathlib import Path

import pytest

from swf.checks import check_store
from swf.data import load_tmas
from swf.pipeline import (
    DEGENERATE_LETTER,
    MAX_LETTER_ATTEMPTS,
    OUTCOME_REWRITTEN,
    STATUS_FAILED,
    STATUS_OK,
    FakeBackend,
    PipelineConfig,
    SamplingConfig,
    request_id,
    request_seed,
    run_pipeline,
)
from swf.prompts import Lens

ROOT = Path(__file__).resolve().parents[1]
MODEL = "fake-model"
KEYS = ["test/example_004", "test/example_010", "test/example_020", "test/example_030", "test/example_040"]
STAGE = "E_craft"


@pytest.fixture(scope="module")
def stories():
    return [s for s in load_tmas(splits=("test",)) if s.key in KEYS]


def make_config(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        model=MODEL,
        store_path=tmp_path / "store.jsonl",
        target_word_fraction=0.4,
        paragraph_window=0.05,
        sampling=SamplingConfig(temperature=1.0, top_p=0.95, seed=7),
        mismatched_letters=True,
        donor_seed=0,
        backend_factory="swf.pipeline:FakeBackend",
        donor_groups_path=ROOT / "annotations" / "tmas_prompt_groups.csv",
    )


def read(path: Path) -> dict[str, dict]:
    return {r["request_id"]: r for r in (json.loads(line) for line in path.read_text().splitlines() if line)}


def rid(story: str, attempt: int = 1) -> str:
    return request_id(story, MODEL, STAGE, attempt=attempt)


def test_request_id_and_seed_of_a_retry():
    assert rid("test/x") == "test/x|fake-model|E_craft"  # ids from before the change are unchanged
    assert rid("test/x", 2) == "test/x|fake-model|E_craft|attempt=2"
    with_editor = request_id("test/x", MODEL, STAGE, editor_model="Q", attempt=3)
    assert with_editor == "test/x|fake-model|E_craft|attempt=3|editor=Q"  # editor tag stays last
    assert request_seed(7, rid("test/x")) != request_seed(7, rid("test/x", 2))
    with pytest.raises(ValueError):
        request_id("test/x", MODEL, STAGE, attempt=0)


def test_salad_letter_is_rewritten_and_the_revision_uses_the_new_one(tmp_path, stories):
    story = KEYS[0]
    config = make_config(tmp_path)
    summary = run_pipeline(stories, FakeBackend(MODEL, salad_ids=frozenset({rid(story)})), config)
    records = read(config.store_path)
    first, second = records[rid(story)], records[rid(story, 2)]
    assert first["status"] == STATUS_FAILED and first["failure_reason"].startswith(DEGENERATE_LETTER)
    assert second["status"] == STATUS_OK and second["result"]["request"]["seed"] == request_seed(7, rid(story, 2))
    assert rid(story, 3) not in records
    revision = records[request_id(story, MODEL, "R2")]  # matched craft revision of the same story
    assert second["checks"]["letter"] in revision["result"]["request"]["user"]
    assert "Pregnancy0" not in revision["result"]["request"]["user"]
    assert summary.n_problems == 0 and summary.counts[STAGE][OUTCOME_REWRITTEN] == 1
    result = check_store(config, list(records.values()), KEYS)
    assert result.passed, result.hard
    assert any("discarded and rewritten" in line for line in result.lines)


def test_letter_that_stays_salad_fails_after_three_tries(tmp_path, stories):
    story = KEYS[0]
    config = make_config(tmp_path)
    salad = frozenset(rid(story, a) for a in range(1, MAX_LETTER_ATTEMPTS + 1))
    summary = run_pipeline(stories, FakeBackend(MODEL, salad_ids=salad), config)
    records = read(config.store_path)
    assert all(records[i]["status"] == STATUS_FAILED for i in salad)
    assert rid(story, MAX_LETTER_ATTEMPTS + 1) not in records
    assert request_id(story, MODEL, "R2") not in records  # never given a word-salad letter
    assert summary.n_problems > 0
    result = check_store(config, list(records.values()), KEYS)
    assert not result.passed and any(DEGENERATE_LETTER in h for h in result.hard)


def test_old_store_with_an_accepted_salad_letter_gets_a_new_letter(tmp_path, stories):
    """Records written before 2026-11-18 accepted word salad as a letter; rerunning replaces it."""
    story = KEYS[0]
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL), config, phases=("draft",))
    run_pipeline(stories, FakeBackend(MODEL), config, phases=("edit",))
    lines = []
    for line in config.store_path.read_text().splitlines():
        r = json.loads(line)
        if r["request_id"] == rid(story):  # make it look like an old, accepted word-salad letter
            r["result"]["text"] = " ".join(f"Pregnancy{i} SiderPointer" for i in range(150))
        lines.append(json.dumps(r))
    config.store_path.write_text("\n".join(lines) + "\n")
    summary = run_pipeline(stories, FakeBackend(MODEL), config)
    records = read(config.store_path)
    assert records[rid(story)]["status"] == STATUS_OK  # the old record is kept as it was
    assert records[rid(story, 2)]["status"] == STATUS_OK
    assert summary.counts[STAGE][OUTCOME_REWRITTEN] == 1
    assert check_store(config, list(records.values()), KEYS).passed


def test_split_run_defers_revisions_until_the_letter_is_rewritten(tmp_path, stories):
    story = KEYS[0]
    config = make_config(tmp_path)
    salad = FakeBackend(MODEL, salad_ids=frozenset({rid(story)}))
    run_pipeline(stories, salad, config, phases=("draft",))
    # The edit phase on another machine wrote only the first try (simulated: run it, then drop try 2).
    run_pipeline(stories, salad, config, phases=("edit",))
    kept = [
        line for line in config.store_path.read_text().splitlines() if json.loads(line)["request_id"] != rid(story, 2)
    ]
    config.store_path.write_text("\n".join(kept) + "\n")
    summary = run_pipeline(stories, salad, config, phases=("revise",))
    records = read(config.store_path)
    assert request_id(story, MODEL, "R2") not in records
    assert summary.counts["R2"]["deferred"] == 1


def test_checker_catches_a_revision_given_a_discarded_letter(tmp_path, stories):
    story = KEYS[0]
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL, salad_ids=frozenset({rid(story)})), config)
    records = read(config.store_path)
    revision = records[request_id(story, MODEL, "R2")]
    revision["result"]["request"]["user"] = revision["result"]["request"]["user"].replace(
        records[rid(story, 2)]["checks"]["letter"], "SALAD"
    )
    result = check_store(config, list(records.values()), KEYS)
    assert any("does not contain the usable letter" in h for h in result.hard)
    assert Lens(revision["lens"]) is Lens.CRAFT


def test_word_salad_at_the_very_end_is_caught():
    from swf.degeneration import is_degenerate, min_function_word_share, min_short_window_share

    prose = "She walked to the door and looked out at the rain, and then she sat down by the fire. " * 12
    salad = "insistence disclosures subsrif concept happening totale positivity sufficient basis helm bt nearby "
    salad += "appeals pressed nou styling notice concurrent lenders injected united punishment Interview Internet"
    assert not is_degenerate(prose)
    salad = (salad + " ") * 2  # 52 salad words, like the end of Llama sample 17 at temperature 1.2
    text = prose + salad  # ~210 words of prose, then 52 salad words: the 200-word windows average it away
    assert min_function_word_share(text) >= 0.15
    assert min_short_window_share(text) < 0.09 and is_degenerate(text)
    # The last 200-word window now reaches the final word (it used to stop up to 49 words short).
    words = (prose * 2).split()
    tail_salad = " ".join(words[:251]) + " " + " ".join(["zork"] * 49)
    assert min_function_word_share(tail_salad) < min_function_word_share(" ".join(words[:300]))


def test_rewritten_is_not_counted_when_the_replacement_also_fails(tmp_path, stories):
    story = KEYS[0]
    config = make_config(tmp_path)
    backend = FakeBackend(MODEL, salad_ids=frozenset({rid(story)}), no_letter_ids=frozenset({rid(story, 2)}))
    summary = run_pipeline(stories, backend, config)
    assert summary.counts[STAGE][OUTCOME_REWRITTEN] == 0  # try 2 failed to parse: no usable letter
    assert summary.n_problems >= 2  # the salad try and the unparseable try both stay problems


def test_old_parse_failure_that_is_salad_is_rewritten_not_a_crash(tmp_path, stories):
    from swf.pipeline import LETTER_PARSE_FAILURE

    story = KEYS[0]
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL), config, phases=("draft",))
    run_pipeline(stories, FakeBackend(MODEL), config, phases=("edit",))
    lines = []
    for line in config.store_path.read_text().splitlines():
        r = json.loads(line)
        if r["request_id"] == rid(story):  # an old record: rejected for parsing, text is word salad
            r["status"], r["failure_reason"] = STATUS_FAILED, f"{LETTER_PARSE_FAILURE}: no LETTER heading"
            r["result"]["text"] = " ".join(f"Pregnancy{i} SiderPointer" for i in range(150))
        lines.append(json.dumps(r))
    config.store_path.write_text("\n".join(lines) + "\n")
    summary = run_pipeline(stories, FakeBackend(MODEL), config)  # used to crash with DegenerateLetterError
    records = read(config.store_path)
    assert records[rid(story, 2)]["status"] == STATUS_OK and summary.counts[STAGE][OUTCOME_REWRITTEN] == 1


def test_declined_revision_is_marked_and_listed(tmp_path, stories):
    from swf.parse import is_declined_revision

    draft = "word " * 400
    assert is_declined_revision(draft, "No revisions needed: the draft already does what the letter asks.")
    assert not is_declined_revision(draft, "word " * 380)
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL), config)
    records = read(config.store_path)
    revision = next(r for r in records.values() if r["stage"] == "R2")
    assert revision["checks"]["declined"] is False
    revision["result"]["text"] = "I think the draft needs no revision, because the letter's points are already met."
    revision["checks"]["declined"] = True
    report = "\n".join(check_store(config, list(records.values()), KEYS).lines)
    assert "declined to write (a short note instead): 1" in report


def test_declined_note_is_recognised_by_its_opening_even_when_long():
    from swf.parse import is_declined_revision

    draft = "word " * 791
    note = (
        "I cannot revise the provided draft to match the editor's letter, as the two documents describe "
        "entirely different stories. "
    ) * 20
    note = note
    assert len(note.split()) > 0.3 * 791  # longer than the old 30% rule allowed
    assert is_declined_revision(draft, note)
    assert is_declined_revision(draft, "No revisions are needed: the draft already does what it sets out to do.")
    story = "I cannot remember the last time it rained like this. " * 80
    assert not is_declined_revision(draft, story)  # first-person story text, full length
