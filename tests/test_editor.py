"""Tests for the fixed editor model and for running the pipeline in phases (JD 2026-11-17)."""

import json
from pathlib import Path

import pytest

from swf.checks import check_store
from swf.data import load_tmas
from swf.pipeline import (
    ALL_PHASES,
    EDITOR_STAGES,
    PHASE_DRAFT,
    PHASE_EDIT,
    PHASE_REVISE,
    ROLE_AUTHOR,
    ROLE_EDITOR,
    EditorConfig,
    FakeBackend,
    PipelineConfig,
    SamplingConfig,
    load_config,
    request_id,
    request_seed,
    run_pipeline,
)
from swf.prompts import Lens

AUTHOR = "author-model"
EDITOR = "editor-model"
ROOT = Path(__file__).resolve().parent.parent
KEYS = (ROOT / "configs" / "canary" / "stories.txt").read_text().strip().split(",")


@pytest.fixture(scope="module")
def stories():
    return [s for s in load_tmas(splits=("test",)) if s.key in KEYS]


def make_config(tmp_path: Path, editor: bool = True) -> PipelineConfig:
    return PipelineConfig(
        model=AUTHOR,
        store_path=tmp_path / "store.jsonl",
        target_word_fraction=0.4,
        paragraph_window=0.05,
        sampling=SamplingConfig(),  # like an API author: nothing sent
        mismatched_letters=True,
        donor_seed=0,
        backend_factory="swf.pipeline:FakeBackend",
        donor_groups_path=ROOT / "annotations" / "tmas_prompt_groups.csv",
        editor=EditorConfig(
            model=EDITOR,
            sampling=SamplingConfig(temperature=1.2, top_p=0.95, seed=20261117),
            backend_factory="swf.pipeline:FakeBackend",
        )
        if editor
        else None,
    )


def records_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def test_letters_come_from_the_editor_and_everything_else_from_the_author(tmp_path, stories):
    config = make_config(tmp_path)
    author, editor = FakeBackend(AUTHOR), FakeBackend(EDITOR)
    summary = run_pipeline(stories, author, config, editor_backend=editor)
    assert summary.n_problems == 0, summary.render()
    author_stages = {FakeBackend.stage_of_id(r) for call in author.calls for r in call}
    editor_stages = {FakeBackend.stage_of_id(r) for call in editor.calls for r in call}
    assert editor_stages == set(EDITOR_STAGES.values())
    assert not author_stages & set(EDITOR_STAGES.values())
    records = records_of(config.store_path)
    assert len(records) == 75
    for r in records:
        is_letter = r["stage"] in EDITOR_STAGES.values()
        assert r["role"] == (ROLE_EDITOR if is_letter else ROLE_AUTHOR)
        assert r["result"]["model"] == (EDITOR if is_letter else AUTHOR)
        assert r["request_id"].endswith(f"|editor={EDITOR}") == is_letter
        seed = r["result"]["request"]["seed"]
        assert seed == (request_seed(20261117, r["request_id"]) if is_letter else None)
    # The letters the author revises with are the editor's letters.
    letter = next(r for r in records if r["request_id"] == request_id(KEYS[0], AUTHOR, "E_craft", editor_model=EDITOR))
    revision = next(r for r in records if r["request_id"] == request_id(KEYS[0], AUTHOR, "R2"))
    assert letter["checks"]["letter"] in revision["result"]["request"]["user"]
    assert check_store(config, records, KEYS).passed


def test_phases_split_across_runs_give_the_same_store_as_one_run(tmp_path, stories):
    one = make_config(tmp_path / "one")
    run_pipeline(stories, FakeBackend(AUTHOR), one, editor_backend=FakeBackend(EDITOR))
    split = make_config(tmp_path / "split")
    s1 = run_pipeline(stories, FakeBackend(AUTHOR), split, phases=(PHASE_DRAFT,))
    assert s1.n_problems == 0 and sum(c["deferred"] for c in s1.counts.values()) == 5 * 13
    editor = FakeBackend(EDITOR)
    s2 = run_pipeline(stories, None, split, editor_backend=editor, phases=(PHASE_EDIT,))  # no author key needed
    assert s2.n_problems == 0 and len(editor.calls) == 1
    s3 = run_pipeline(stories, FakeBackend(AUTHOR), split, phases=(PHASE_REVISE,))
    assert s3.n_problems == 0
    by_id = lambda path: {r["request_id"]: r["result"]["text"] for r in records_of(path)}  # noqa: E731
    assert by_id(one.store_path) == by_id(split.store_path)


def test_missing_backends_fail_loudly(tmp_path, stories):
    config = make_config(tmp_path)
    with pytest.raises(ValueError, match="editor_backend"):
        run_pipeline(stories, FakeBackend(AUTHOR), config)
    with pytest.raises(ValueError, match="author backend"):
        run_pipeline(stories, None, config, editor_backend=FakeBackend(EDITOR), phases=ALL_PHASES)
    with pytest.raises(ValueError, match="unknown phases"):
        run_pipeline(stories, FakeBackend(AUTHOR), config, phases=("drafts",))


def test_without_an_editor_the_author_writes_the_letters(tmp_path, stories):
    config = make_config(tmp_path, editor=False)
    author = FakeBackend(AUTHOR)
    run_pipeline(stories, author, config)
    records = records_of(config.store_path)
    assert all(r["role"] == ROLE_AUTHOR and "|editor=" not in r["request_id"] for r in records)


def test_check_catches_wrong_editor_settings(tmp_path, stories):
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(AUTHOR), config, editor_backend=FakeBackend(EDITOR))
    records = records_of(config.store_path)
    letter = next(r for r in records if r["role"] == ROLE_EDITOR)
    letter["result"]["extra"]["sent_params"]["temperature"] = 0.7
    hard = check_store(config, records, KEYS).hard
    assert len(hard) == 1 and "temperature=0.7" in hard[0] and "|editor=" in hard[0]


def test_editor_config_loads_from_toml(tmp_path):
    path = tmp_path / "run.toml"
    path.write_text(
        """
model = "gpt-5.5-2026-04-23"
store_path = "x.jsonl"
target_word_fraction = 0.4
paragraph_window = 0.05
mismatched_letters = true
donor_seed = 0
[sampling]
[backend]
factory = "swf.backends:make_backend"
[editor]
model = "Qwen/Qwen3.8-27B"
[editor.sampling]
temperature = 1.2
top_p = 0.95
seed = 20261117
[editor.backend]
factory = "swf.backends:make_backend"
[editor.backend.args]
base_url = "http://localhost:8001/v1"
extra_body = { chat_template_kwargs = { enable_thinking = false } }
""",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.editor.model == "Qwen/Qwen3.8-27B" and config.editor.sampling.temperature == 1.2
    assert config.editor.backend_args["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    path.write_text(path.read_text().replace('model = "Qwen/Qwen3.8-27B"\n', ""), encoding="utf-8")
    with pytest.raises(ValueError, match="editor"):
        load_config(path)


def test_letter_lens_check_still_uses_the_editor_letter(tmp_path, stories):
    bad = request_id(KEYS[1], AUTHOR, EDITOR_STAGES[Lens.CRAFT], editor_model=EDITOR)
    config = make_config(tmp_path)
    run_pipeline(
        stories, FakeBackend(AUTHOR), config, editor_backend=FakeBackend(EDITOR, no_letter_ids=frozenset({bad}))
    )
    result = check_store(config, records_of(config.store_path), KEYS)
    assert result.passed, result.hard  # 1 of 20 letters failing is allowed and its revisions are excused


def test_check_catches_letters_or_texts_from_the_wrong_model(tmp_path, stories):
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(AUTHOR), config, editor_backend=FakeBackend(EDITOR))
    records = records_of(config.store_path)
    letter = next(r for r in records if r["role"] == ROLE_EDITOR)
    revision = next(r for r in records if r["stage"] == "R3")
    letter["result"]["model"] = AUTHOR
    revision["result"]["model"] = EDITOR
    hard = check_store(config, records, KEYS).hard
    assert len(hard) == 2 and all("written by" in h for h in hard)
    revision["result"]["model"] = AUTHOR
    letter["result"]["model"] = EDITOR
    letter["role"] = ROLE_AUTHOR
    assert any("role 'author'" in h for h in check_store(config, records, KEYS).hard)


def test_reparsed_letter_is_not_left_as_a_problem(tmp_path, stories, monkeypatch):
    import swf.pipeline as pipeline_module

    config = make_config(tmp_path)
    real = pipeline_module._editor_checks

    def strict(lens, part_one, draft):
        inner = real(lens, part_one, draft)

        def checks(text):
            if lens is Lens.CREATIVITY:
                raise pipeline_module.LetterParseError("too strict")
            return inner(text)

        return checks

    monkeypatch.setattr(pipeline_module, "_editor_checks", strict)
    run_pipeline(stories, FakeBackend(AUTHOR), config, editor_backend=FakeBackend(EDITOR))
    monkeypatch.setattr(pipeline_module, "_editor_checks", real)
    summary = run_pipeline(stories, FakeBackend(AUTHOR), config, editor_backend=FakeBackend(EDITOR))
    assert summary.counts["E_creativity"]["reparsed"] == 5
    assert summary.counts["E_creativity"]["failed"] == 0
    assert summary.n_problems == 0, summary.render()


def test_edit_phase_before_any_draft_defers_rather_than_fails(tmp_path, stories):
    config = make_config(tmp_path)
    summary = run_pipeline(stories, None, config, editor_backend=FakeBackend(EDITOR), phases=(PHASE_EDIT,))
    assert summary.n_problems == 5 * 4  # editors are skipped: they need drafts, which do not exist
    assert summary.counts["P1"]["deferred"] == 5


def test_check_counts_letters_the_current_parser_recovers_as_recovered(tmp_path, stories, monkeypatch):
    import swf.pipeline as pipeline_module

    config = make_config(tmp_path)
    real = pipeline_module._editor_checks

    def strict(lens, part_one, draft):
        inner = real(lens, part_one, draft)

        def checks(text):
            if lens is Lens.CREATIVITY:
                raise pipeline_module.LetterParseError("too strict")
            return inner(text)

        return checks

    monkeypatch.setattr(pipeline_module, "_editor_checks", strict)
    run_pipeline(stories, FakeBackend(AUTHOR), config, editor_backend=FakeBackend(EDITOR))
    monkeypatch.setattr(pipeline_module, "_editor_checks", real)
    run_pipeline(stories, FakeBackend(AUTHOR), config, editor_backend=FakeBackend(EDITOR))
    result = check_store(config, records_of(config.store_path), KEYS)
    assert result.passed, result.hard  # 5 of 20 stored as failed, all recovered: not over the 10% limit
    assert any("recovered by the current parser" in line for line in result.lines)
