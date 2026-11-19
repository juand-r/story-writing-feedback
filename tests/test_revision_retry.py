"""A revision cut off by the length limit is written again with a new seed (JD 2026-11-18).

Four Llama revisions in the full run never stopped (about 24,000 words each, until the context was
full). JD: regenerate them, with a different seed. The cut-off try stays in the store (status
truncated); the new try has its own request id ("...|attempt=2") and therefore its own seed.
"""

import json
from pathlib import Path

import pytest

from swf.checks import check_store
from swf.data import load_tmas
from swf.pipeline import (
    MAX_REVISION_ATTEMPTS,
    OUTCOME_REWRITTEN,
    STATUS_OK,
    STATUS_TRUNCATED,
    FakeBackend,
    PipelineConfig,
    SamplingConfig,
    assign_donors,
    load_groups,
    request_id,
    request_seed,
    run_pipeline,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = "fake-model"
KEYS = ["test/example_004", "test/example_010", "test/example_020", "test/example_030", "test/example_040"]
GROUPS = ROOT / "annotations" / "tmas_prompt_groups.csv"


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
        donor_groups_path=GROUPS,
    )


def read(path: Path) -> dict[str, dict]:
    return {r["request_id"]: r for r in (json.loads(line) for line in path.read_text().splitlines() if line)}


def mismatched_rid(story: str, attempt: int = 1) -> str:
    donor = assign_donors(KEYS, 0, load_groups(GROUPS))[story]
    return request_id(story, MODEL, "R3x", donor, attempt=attempt)


def test_truncated_revision_is_written_again_with_a_new_seed(tmp_path, stories):
    story = KEYS[0]
    first_id, second_id = mismatched_rid(story), mismatched_rid(story, 2)
    assert second_id == first_id + "|attempt=2"
    config = make_config(tmp_path)
    summary = run_pipeline(stories, FakeBackend(MODEL, truncate_ids=frozenset({first_id})), config)
    records = read(config.store_path)
    first, second = records[first_id], records[second_id]
    assert first["status"] == STATUS_TRUNCATED  # kept, never overwritten
    assert second["status"] == STATUS_OK
    assert second["result"]["request"]["seed"] == request_seed(7, second_id) != first["result"]["request"]["seed"]
    assert second["result"]["request"]["user"] == first["result"]["request"]["user"]  # same prompt
    assert mismatched_rid(story, 3) not in records
    assert summary.n_problems == 0 and summary.counts["R3x"][OUTCOME_REWRITTEN] == 1
    result = check_store(config, list(records.values()), KEYS)
    assert result.passed, result.hard
    assert any("cut off and written again" in line for line in result.lines)


def test_revision_that_keeps_running_away_fails_after_the_last_try(tmp_path, stories):
    story = KEYS[0]
    ids = frozenset(mismatched_rid(story, a) for a in range(1, MAX_REVISION_ATTEMPTS + 1))
    config = make_config(tmp_path)
    summary = run_pipeline(stories, FakeBackend(MODEL, truncate_ids=ids), config)
    records = read(config.store_path)
    assert all(records[i]["status"] == STATUS_TRUNCATED for i in ids)
    assert mismatched_rid(story, MAX_REVISION_ATTEMPTS + 1) not in records
    assert summary.n_problems == MAX_REVISION_ATTEMPTS
    result = check_store(config, list(records.values()), KEYS)
    assert not result.passed and all(any(i in h for h in result.hard) for i in ids)


def test_two_cut_off_tries_then_a_good_one_and_a_cached_rerun(tmp_path, stories):
    story = KEYS[0]
    ids = frozenset({mismatched_rid(story), mismatched_rid(story, 2)})
    config = make_config(tmp_path)
    summary = run_pipeline(stories, FakeBackend(MODEL, truncate_ids=ids), config)
    records = read(config.store_path)
    assert records[mismatched_rid(story, 3)]["status"] == STATUS_OK
    assert summary.n_problems == 0 and summary.counts["R3x"][OUTCOME_REWRITTEN] == 2
    again = FakeBackend(MODEL)
    summary = run_pipeline(stories, again, config)  # everything stored: no calls, no problems
    assert [r for call in again.calls for r in call] == [] and summary.n_problems == 0
    assert check_store(config, list(read(config.store_path).values()), KEYS).passed


def test_rerun_on_an_old_store_retries_only_the_truncated_revision(tmp_path, stories):
    # The full-run case: a store written before this change holds the cut-off try and no attempt 2.
    story = KEYS[0]
    first_id, second_id = mismatched_rid(story), mismatched_rid(story, 2)
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL, truncate_ids=frozenset({first_id})), config)
    lines = config.store_path.read_text().splitlines()
    config.store_path.write_text("".join(line + "\n" for line in lines if json.loads(line)["request_id"] != second_id))
    backend = FakeBackend(MODEL)
    summary = run_pipeline(stories, backend, config)
    assert [r for call in backend.calls for r in call] == [second_id]
    assert read(config.store_path)[second_id]["status"] == STATUS_OK
    assert summary.n_problems == 0


def test_attempt_of_reads_the_attempt_number():
    from swf.pipeline import attempt_of

    assert attempt_of(mismatched_rid(KEYS[0])) == 1
    assert attempt_of(mismatched_rid(KEYS[0], 3)) == 3
    assert attempt_of(request_id("s", MODEL, "E_craft", editor_model="Q", attempt=2)) == 2
