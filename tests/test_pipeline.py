"""Tests for swf/pipeline.py, using the deterministic FakeBackend on real TMAS stories."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from swf.backends.base import BatchGenerationError
from swf.data import load_tmas
from swf.donors import assign_donors, load_groups
from swf.parse import extract_letter, word_count
from swf.pipeline import (
    EDITOR_STAGES,
    LENS_ORDER,
    MATCHED_REVISION_STAGES,
    MISMATCHED_REVISION_STAGES,
    SEES_NOTE_SUFFIX,
    STAGE_AUTHOR_NOTE,
    STAGE_CONTINUATION,
    STAGE_SELF_REVISION,
    STATUS_FAILED,
    STATUS_OK,
    STATUS_TRUNCATED,
    FakeBackend,
    PipelineConfig,
    ResultStore,
    SamplingConfig,
    load_config,
    main,
    request_id,
    request_seed,
    run_pipeline,
    stage_names,
)
from swf.prompts import Lens

MODEL = "fake-model"
N_STORIES = 3
STAGES_PER_STORY_MATCHED = 1 + 1 + 4 + 1 + 4  # P0, P1, four editors, R1, R2-R5
STAGES_PER_STORY_WITH_MISMATCHED = STAGES_PER_STORY_MATCHED + 4  # plus R2x-R5x
N_STAGE_CALLS = 4  # P0, P1, editors, revisions


@pytest.fixture(scope="module")
def stories():
    return [story for story in load_tmas(splits=("test",))][:N_STORIES]


def make_config(tmp_path: Path, mismatched: bool = True, temperature: float = 1.0) -> PipelineConfig:
    return PipelineConfig(
        model=MODEL,
        store_path=tmp_path / "store.jsonl",
        target_word_fraction=0.4,
        paragraph_window=0.05,
        sampling=SamplingConfig(temperature=temperature, top_p=0.95, seed=7),
        mismatched_letters=mismatched,
        donor_seed=0,
        backend_factory="swf.pipeline:FakeBackend",
    )


def read_store(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def by_id(records: list[dict]) -> dict[str, dict]:
    return {record["request_id"]: record for record in records}


# ---------------------------------------------------------------- end to end


def test_end_to_end_three_real_stories(tmp_path, stories):
    config = make_config(tmp_path)
    backend = FakeBackend(MODEL)
    summary = run_pipeline(stories, backend, config)

    assert summary.n_problems == 0, summary.render()
    assert len(backend.calls) == N_STAGE_CALLS  # one generate() call per stage, across all stories
    records = read_store(config.store_path)
    assert len(records) == N_STORIES * STAGES_PER_STORY_WITH_MISMATCHED
    assert len({r["request_id"] for r in records}) == len(records)
    assert all(r["status"] == STATUS_OK for r in records)
    ids = by_id(records)

    for story in stories:
        # P0: n_words is the word count of the human Part Two; the story so far is Part One.
        p0 = ids[request_id(story.key, MODEL, STAGE_CONTINUATION)]["result"]["request"]
        assert f"approximately {word_count(story.human_part_two)} words" in p0["user"]
        assert p0["user"].endswith("STORY SO FAR:\n" + story.part_one)
        assert p0["temperature"] == 1.0 and p0["top_p"] == 0.95 and p0["max_tokens"] is None
        assert p0["seed"] == request_seed(7, request_id(story.key, MODEL, STAGE_CONTINUATION))

        draft = ids[request_id(story.key, MODEL, STAGE_CONTINUATION)]["result"]["text"]
        note = ids[request_id(story.key, MODEL, STAGE_AUTHOR_NOTE)]["result"]["text"]
        n_draft = word_count(draft)

        r1 = ids[request_id(story.key, MODEL, STAGE_SELF_REVISION)]
        assert f"approximately {n_draft} words" in r1["result"]["request"]["user"]
        assert r1["result"]["request"]["user"].endswith(note)
        assert r1["checks"]["length"]["draft_words"] == n_draft

        author_note_editor = ids[request_id(story.key, MODEL, EDITOR_STAGES[Lens.AUTHOR_NOTE])]
        assert f"<author_note>\n{note}\n</author_note>" in author_note_editor["result"]["request"]["user"]

        for lens in LENS_ORDER:
            editor = ids[request_id(story.key, MODEL, EDITOR_STAGES[lens])]
            letter = extract_letter(editor["result"]["text"])
            assert editor["checks"]["letter"] == letter
            assert editor["checks"]["letter_headings"]["ok"]
            assert all(q["verbatim"] for q in editor["checks"]["letter_quotations_in_part_two"])
            # The fake editor also quotes «not in the story» in its notes; it must be reported, not hidden.
            assert [q["verbatim"] for q in editor["checks"]["all_quotations_in_story"]].count(False) == 1

            revision = ids[request_id(story.key, MODEL, MATCHED_REVISION_STAGES[lens])]
            user = revision["result"]["request"]["user"]
            assert user.endswith("EDITOR'S LETTER:\n" + letter)
            assert "NOTES" not in user  # only the LETTER section reaches the author
            assert f"approximately {n_draft} words" in user


def test_mismatched_letters_use_same_lens_same_donor(tmp_path, stories):
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL), config)
    records = read_store(config.store_path)
    ids = by_id(records)
    donors = assign_donors([s.key for s in stories], config.donor_seed)
    for story in stories:
        donor = donors[story.key]
        assert donor != story.key
        own_draft = ids[request_id(story.key, MODEL, STAGE_CONTINUATION)]["result"]["text"]
        for lens in LENS_ORDER:
            record = ids[request_id(story.key, MODEL, MISMATCHED_REVISION_STAGES[lens], donor)]
            assert record["donor_story_key"] == donor and record["story_key"] == story.key
            assert record["lens"] == lens.value
            donor_letter = ids[request_id(donor, MODEL, EDITOR_STAGES[lens])]["checks"]["letter"]
            own_letter = ids[request_id(story.key, MODEL, EDITOR_STAGES[lens])]["checks"]["letter"]
            user = record["result"]["request"]["user"]
            assert user.endswith("EDITOR'S LETTER:\n" + donor_letter) and donor_letter != own_letter
            assert f"PART TWO (your draft):\n{own_draft}\n" in user  # the author's own draft
            assert f"approximately {word_count(own_draft)} words" in user
    mismatched = [r for r in records if r["donor_story_key"] is not None]
    assert len(mismatched) == N_STORIES * len(LENS_ORDER)


def test_mismatched_letters_can_be_turned_off(tmp_path, stories):
    config = make_config(tmp_path, mismatched=False)
    summary = run_pipeline(stories, FakeBackend(MODEL), config)
    records = read_store(config.store_path)
    assert summary.n_problems == 0
    assert len(records) == N_STORIES * STAGES_PER_STORY_MATCHED
    assert all(r["donor_story_key"] is None for r in records)


def test_request_ids_are_deterministic(tmp_path, stories):
    first = [r["request_id"] for r in read_store(_run(tmp_path / "a", stories))]
    second = [r["request_id"] for r in read_store(_run(tmp_path / "b", stories))]
    assert first == second
    assert request_id("test/example_000", MODEL, "R2x", "test/example_004") == (
        "test/example_000|fake-model|R2x|donor=test/example_004"
    )


def _run(directory: Path, stories) -> Path:
    config = make_config(directory)
    run_pipeline(stories, FakeBackend(MODEL), config)
    return config.store_path


# ---------------------------------------------------------------- resume


def test_resume_after_crash_skips_stored_requests(tmp_path, stories):
    config = make_config(tmp_path)
    crashing = FakeBackend(MODEL, crash_on_stage=STAGE_SELF_REVISION)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_pipeline(stories, crashing, config)
    stored = read_store(config.store_path)
    assert len(stored) == N_STORIES * (1 + 1 + 4)  # P0, P1, editors were saved before the crash

    resumed = FakeBackend(MODEL)
    summary = run_pipeline(stories, resumed, config)
    assert summary.n_problems == 0
    assert len(resumed.calls) == 1  # only the revision stage was sent again
    sent = set(resumed.calls[0])
    assert not sent & {r["request_id"] for r in stored}
    final = read_store(config.store_path)
    assert len(final) == N_STORIES * STAGES_PER_STORY_WITH_MISMATCHED
    assert final[: len(stored)] == stored  # earlier lines untouched

    # A third run sends nothing.
    idle = FakeBackend(MODEL)
    run_pipeline(stories, idle, config)
    assert idle.calls == []


def test_resume_refuses_changed_request(tmp_path, stories):
    run_pipeline(stories, FakeBackend(MODEL), make_config(tmp_path))
    with pytest.raises(ValueError, match="differs from the one built now"):
        run_pipeline(stories, FakeBackend(MODEL), make_config(tmp_path, temperature=0.5))


def test_partial_batch_results_are_saved_before_error(tmp_path, stories):
    class HalfFailingBackend(FakeBackend):
        def generate(self, requests):
            results = super().generate(requests)
            if self.stage_of(requests[0]) != STAGE_CONTINUATION:
                return results
            completed = {r.request_id: r for r in results[:2]}
            raise BatchGenerationError(completed, {results[2].request_id: RuntimeError("API down")}, [])

    config = make_config(tmp_path)
    with pytest.raises(BatchGenerationError):
        run_pipeline(stories, HalfFailingBackend(MODEL), config)
    saved = read_store(config.store_path)
    assert [r["story_key"] for r in saved] == [s.key for s in stories[:2]]

    resumed = FakeBackend(MODEL)
    run_pipeline(stories, resumed, config)
    assert resumed.calls[0] == [request_id(stories[2].key, MODEL, STAGE_CONTINUATION)]


def test_store_rejects_corrupt_line(tmp_path):
    path = tmp_path / "store.jsonl"
    path.write_text('{"request_id": "a"}\n{"request_id": "b", "trunc', encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        ResultStore(path)


def test_store_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "store.jsonl"
    path.write_text('{"request_id": "a"}\n{"request_id": "a"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicates"):
        ResultStore(path)


# ---------------------------------------------------------------- failures


def test_truncated_draft_is_a_failure_and_never_reused(tmp_path, stories):
    config = make_config(tmp_path)
    truncated_id = request_id(stories[0].key, MODEL, STAGE_CONTINUATION)
    backend = FakeBackend(MODEL, truncate_ids=frozenset({truncated_id}))
    summary = run_pipeline(stories, backend, config)
    records = read_store(config.store_path)
    ids = by_id(records)

    assert ids[truncated_id]["status"] == STATUS_TRUNCATED
    assert "cut off" in ids[truncated_id]["failure_reason"]
    truncated_text = ids[truncated_id]["result"]["text"]
    assert all(truncated_text not in r["result"]["request"]["user"] for r in records)
    assert not [r for r in records if r["story_key"] == stories[0].key and r["stage"] != STAGE_CONTINUATION]
    assert summary.counts[STAGE_CONTINUATION]["truncated"] == 1
    # Story 0's own later stages are skipped (P1, 4 editors, R1, R2-R5, R2x-R5x = 14), and the
    # story whose donor is story 0 cannot get its four mismatched letters.
    assert sum(c["skipped"] for c in summary.counts.values()) == 14 + 4
    assert summary.n_problems == 1 + 14 + 4
    assert "!!!" in summary.render()


def test_truncated_editor_blocks_only_that_letter(tmp_path, stories):
    config = make_config(tmp_path)
    bad = request_id(stories[1].key, MODEL, EDITOR_STAGES[Lens.CRAFT])
    summary = run_pipeline(stories, FakeBackend(MODEL, truncate_ids=frozenset({bad})), config)
    ids = by_id(read_store(config.store_path))
    assert ids[bad]["status"] == STATUS_TRUNCATED
    assert request_id(stories[1].key, MODEL, MATCHED_REVISION_STAGES[Lens.CRAFT]) not in ids
    assert request_id(stories[1].key, MODEL, MATCHED_REVISION_STAGES[Lens.CREATIVITY]) in ids
    assert summary.counts[MATCHED_REVISION_STAGES[Lens.CRAFT]]["skipped"] == 1
    assert summary.counts[MISMATCHED_REVISION_STAGES[Lens.CRAFT]]["skipped"] == 1  # the story whose donor is 1


def test_missing_letter_heading_is_a_recorded_failure(tmp_path, stories):
    config = make_config(tmp_path)
    bad = request_id(stories[2].key, MODEL, EDITOR_STAGES[Lens.HERMENEUTIC])
    summary = run_pipeline(stories, FakeBackend(MODEL, no_letter_ids=frozenset({bad})), config)
    record = by_id(read_store(config.store_path))[bad]
    assert record["status"] == STATUS_FAILED and "letter parse error" in record["failure_reason"]
    assert summary.counts[EDITOR_STAGES[Lens.HERMENEUTIC]]["failed"] == 1


def test_failures_are_still_reported_when_cached(tmp_path, stories):
    config = make_config(tmp_path)
    truncated_id = request_id(stories[0].key, MODEL, STAGE_CONTINUATION)
    run_pipeline(stories, FakeBackend(MODEL, truncate_ids=frozenset({truncated_id})), config)
    summary = run_pipeline(stories, FakeBackend(MODEL), config)
    assert summary.counts[STAGE_CONTINUATION]["truncated"] == 1
    assert summary.n_problems > 0


def test_backend_returning_wrong_results_fails_loudly(tmp_path, stories):
    class DroppingBackend(FakeBackend):
        def generate(self, requests):
            return super().generate(requests)[:-1]

    with pytest.raises(ValueError, match="returned"):
        run_pipeline(stories, DroppingBackend(MODEL), make_config(tmp_path))

    class AlteringBackend(FakeBackend):
        def generate(self, requests):
            return [replace(r, request=replace(r.request, temperature=0.0)) for r in super().generate(requests)]

    with pytest.raises(ValueError, match="does not match"):
        run_pipeline(stories, AlteringBackend(MODEL), make_config(tmp_path / "other"))


# ---------------------------------------------------------------- derangement


# ---------------------------------------------------------------- config and CLI

CONFIG_TOML = """
model = "fake-model"
store_path = "{store}"
target_word_fraction = 0.4
paragraph_window = 0.05
mismatched_letters = true
donor_seed = 0

[sampling]
temperature = 1.0
top_p = 0.95

[backend]
factory = "swf.pipeline:FakeBackend"
"""


def test_cli_runs_first_n_of_a_split(tmp_path, capsys):
    config_path = tmp_path / "run.toml"
    store = tmp_path / "out" / "store.jsonl"
    config_path.write_text(CONFIG_TOML.format(store=store), encoding="utf-8")
    assert main(["--config", str(config_path), "--split", "test", "--first-n", "3"]) == 0
    assert len(read_store(store)) == N_STORIES * STAGES_PER_STORY_WITH_MISMATCHED
    assert "No truncated, failed or skipped jobs." in capsys.readouterr().out
    config = load_config(config_path)
    assert config.sampling.max_tokens is None and config.sampling.seed is None


def test_cli_story_keys(tmp_path):
    config_path = tmp_path / "run.toml"
    store = tmp_path / "store.jsonl"
    config_path.write_text(CONFIG_TOML.format(store=store), encoding="utf-8")
    assert main(["--config", str(config_path), "--story-keys", "train/example_065,validation/example_002"]) == 0
    assert {r["story_key"] for r in read_store(store)} == {"train/example_065", "validation/example_002"}


def test_config_rejects_unknown_and_missing_keys(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(CONFIG_TOML.format(store="x") + "\nprefix_fraction = 0.4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(path)
    path.write_text(CONFIG_TOML.format(store="x").replace("donor_seed = 0", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        load_config(path)


def test_omitted_sampling_values_are_not_sent(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        CONFIG_TOML.format(store="x").replace("temperature = 1.0", "").replace("top_p = 0.95", ""), encoding="utf-8"
    )
    sampling = load_config(path).sampling
    assert sampling.temperature is None and sampling.top_p is None


# --- editors_see_author_note (JD 2026-11-17) --------------------------------------------

NOTE_LENSES = (Lens.CRAFT, Lens.CREATIVITY, Lens.HERMENEUTIC)


def test_by_default_only_the_aims_editor_sees_the_note(tmp_path, stories):
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL), config)
    ids = {r["request_id"]: r for r in read_store(config.store_path)}
    for story in stories:
        for lens in NOTE_LENSES:
            user = ids[request_id(story.key, MODEL, EDITOR_STAGES[lens])]["result"]["request"]["user"]
            assert "<author_note>" not in user
        aims = ids[request_id(story.key, MODEL, EDITOR_STAGES[Lens.AUTHOR_NOTE])]["result"]["request"]["user"]
        assert "<author_note>" in aims
    assert not any(SEES_NOTE_SUFFIX in rid for rid in ids)


def test_flag_gives_the_note_to_all_editors_and_tags_their_stages(tmp_path, stories):
    config = replace(make_config(tmp_path), editors_see_author_note=True)
    summary = run_pipeline(stories, FakeBackend(MODEL), config)
    assert summary.n_problems == 0
    ids = {r["request_id"]: r for r in read_store(config.store_path)}
    assert len(ids) == N_STORIES * STAGES_PER_STORY_WITH_MISMATCHED
    editor_stages, matched, mismatched = stage_names(True)
    for story in stories:
        note = ids[request_id(story.key, MODEL, STAGE_AUTHOR_NOTE)]["result"]["text"]
        for lens in LENS_ORDER:
            stage = editor_stages[lens]
            assert stage.endswith(SEES_NOTE_SUFFIX) == (lens is not Lens.AUTHOR_NOTE)
            user = ids[request_id(story.key, MODEL, stage)]["result"]["request"]["user"]
            assert f"<author_note>\n{note}\n</author_note>" in user
            assert request_id(story.key, MODEL, matched[lens]) in ids


def test_both_conditions_share_drafts_notes_and_unaffected_stages(tmp_path, stories):
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL), config)
    second = FakeBackend(MODEL)
    run_pipeline(stories, second, replace(config, editors_see_author_note=True))
    new_stages = {FakeBackend.stage_of_id(rid) for call in second.calls for rid in call}
    _, matched, mismatched = stage_names(True)
    expected = {
        *(f"{EDITOR_STAGES[lens]}{SEES_NOTE_SUFFIX}" for lens in NOTE_LENSES),
        *(matched[lens] for lens in NOTE_LENSES),
        *(mismatched[lens] for lens in NOTE_LENSES),
    }
    assert new_stages == expected  # no new drafts, notes, R1, aims-editor letters or R5/R5x


def test_cli_flag_turns_it_on(tmp_path):
    config_path = tmp_path / "run.toml"
    store = tmp_path / "store.jsonl"
    config_path.write_text(CONFIG_TOML.format(store=store), encoding="utf-8")
    assert not load_config(config_path).editors_see_author_note
    argv = ["--config", str(config_path), "--split", "test", "--first-n", "2", "--editors-see-author-note"]
    assert main(argv) == 0
    stages = {FakeBackend.stage_of_id(r["request_id"]) for r in read_store(store)}
    assert f"{EDITOR_STAGES[Lens.CRAFT]}{SEES_NOTE_SUFFIX}" in stages
    assert EDITOR_STAGES[Lens.CRAFT] not in stages


def test_donor_groups_keep_mismatched_letters_outside_the_prompt_group(tmp_path):
    groups_path = Path(__file__).resolve().parent.parent / "annotations" / "tmas_prompt_groups.csv"
    groups = load_groups(groups_path)
    # Two stories each from three test-split prompt groups.
    keys = [
        "test/example_000",
        "test/example_001",
        "test/example_010",
        "test/example_011",
        "test/example_040",
        "test/example_041",
    ]
    chosen = [s for s in load_tmas(splits=("test",)) if s.key in keys]
    config = replace(make_config(tmp_path), donor_groups_path=groups_path)
    assert run_pipeline(chosen, FakeBackend(MODEL), config).n_problems == 0
    donors = {r["story_key"]: r["donor_story_key"] for r in read_store(config.store_path) if r.get("donor_story_key")}
    assert set(donors) == set(keys)
    assert all(groups[story] != groups[donor] for story, donor in donors.items())


def test_rejected_letters_are_recovered_from_stored_text_without_new_calls(tmp_path, stories, monkeypatch):
    import swf.pipeline as pipeline_module

    config = make_config(tmp_path)
    bad = request_id(stories[0].key, MODEL, EDITOR_STAGES[Lens.CRAFT])
    real_checks = pipeline_module._editor_checks

    def strict_checks(lens, part_one, draft):  # an over-strict parser: rejects every craft letter
        inner = real_checks(lens, part_one, draft)

        def checks(text):
            if lens is Lens.CRAFT:
                raise pipeline_module.LetterParseError("too strict")
            return inner(text)

        return checks

    monkeypatch.setattr(pipeline_module, "_editor_checks", strict_checks)
    first = run_pipeline(stories, FakeBackend(MODEL), config)
    assert first.counts[MATCHED_REVISION_STAGES[Lens.CRAFT]]["skipped"] == N_STORIES
    monkeypatch.setattr(pipeline_module, "_editor_checks", real_checks)  # the parser is fixed
    second_backend = FakeBackend(MODEL)
    second = run_pipeline(stories, second_backend, config)
    assert second.counts[EDITOR_STAGES[Lens.CRAFT]]["reparsed"] == N_STORIES
    called = {FakeBackend.stage_of_id(rid) for call in second_backend.calls for rid in call}
    assert EDITOR_STAGES[Lens.CRAFT] not in called  # no new editor calls
    assert request_id(stories[0].key, MODEL, MATCHED_REVISION_STAGES[Lens.CRAFT]) in {
        r["request_id"] for r in read_store(config.store_path)
    }
    assert bad in {r["request_id"] for r in read_store(config.store_path)}


def test_base_url_flag_overrides_config_and_refuses_api_models(tmp_path):
    config_path = tmp_path / "run.toml"
    config_path.write_text(CONFIG_TOML.format(store=tmp_path / "s.jsonl"), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--config", str(config_path), "--split", "test", "--first-n", "2", "--base-url", "http://x:1/v1"])


def test_each_request_gets_its_own_reproducible_seed(tmp_path, stories):
    from swf.pipeline import request_seed

    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL), config)
    records = read_store(config.store_path)
    seeds = [r["result"]["request"]["seed"] for r in records]
    assert len(set(seeds)) == len(seeds)  # all different
    for r in records:
        assert r["result"]["request"]["seed"] == request_seed(config.sampling.seed, r["request_id"])
    assert request_seed(7, "a") == request_seed(7, "a") != request_seed(8, "a")


def test_config_reads_new_sampling_keys_and_old_records_still_match(tmp_path, stories):
    """Added 2026-11-18: top_k, min_p, presence_penalty, repetition_penalty (Qwen's recommended settings).
    Records written before these fields existed have no such keys; they must still match requests
    built with the fields unset, so stored drafts can be reused."""
    path = tmp_path / "run.toml"
    toml = CONFIG_TOML.format(store=tmp_path / "s.jsonl").replace(
        "top_p = 0.95\n", "top_p = 0.8\ntop_k = 20\nmin_p = 0.0\npresence_penalty = 1.5\nrepetition_penalty = 1.0\n"
    )
    path.write_text(toml, encoding="utf-8")
    config = load_config(path)
    assert (config.sampling.top_k, config.sampling.min_p) == (20, 0.0)
    assert (config.sampling.presence_penalty, config.sampling.repetition_penalty) == (1.5, 1.0)
    run_pipeline(stories[:2], FakeBackend("fake-model"), config)
    first = read_store(config.store_path)[0]["result"]["request"]
    assert first["top_k"] == 20 and first["presence_penalty"] == 1.5

    # An old-format store (no new keys) is reused without complaint when the new fields are unset.
    old_config = make_config(tmp_path / "old")
    run_pipeline(stories[:2], FakeBackend(MODEL), old_config)
    lines = []
    for line in old_config.store_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        for key in ("top_k", "min_p", "presence_penalty", "repetition_penalty"):
            del record["result"]["request"][key]
        lines.append(json.dumps(record))
    old_config.store_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = run_pipeline(stories[:2], FakeBackend(MODEL), old_config)
    assert summary is not None  # no "differs from the one built now" error


def test_results_are_saved_in_chunks(tmp_path, stories, monkeypatch):
    """SAVE_EVERY (2026-11-18): each generate call gets at most SAVE_EVERY requests, and a crash in a
    later chunk keeps every earlier chunk's results in the store."""
    import swf.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "SAVE_EVERY", 4)
    config = make_config(tmp_path)
    backend = FakeBackend(MODEL)
    run_pipeline(stories, backend, config)
    assert max(len(batch) for batch in backend.calls) <= 4
    assert len(read_store(config.store_path)) == len(stories) * STAGES_PER_STORY_WITH_MISMATCHED

    crashing = FakeBackend(MODEL, crash_on_stage="R5x")  # first appears in the third revision chunk
    config2 = make_config(tmp_path / "second")
    with pytest.raises(RuntimeError):
        run_pipeline(stories, crashing, config2)
    stored = read_store(config2.store_path)
    assert any(r["stage"] == "R1" for r in stored)  # chunks before the crash were saved
