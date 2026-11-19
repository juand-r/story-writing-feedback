"""Seeding a "+note" store from a finished no-note store (JD 2026-11-18)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from swf.data import load_tmas
from swf.pipeline import SEES_NOTE_SUFFIX, FakeBackend, PipelineConfig, SamplingConfig, run_pipeline
from swf.seed import REUSED_STAGES, seed_note_store

ROOT = Path(__file__).resolve().parents[1]
MODEL = "fake-model"
KEYS = ["test/example_004", "test/example_010", "test/example_020", "test/example_030", "test/example_040"]


@pytest.fixture(scope="module")
def stories():
    return [s for s in load_tmas(splits=("test",)) if s.key in KEYS]


def make_config(path: Path, sees_note: bool) -> PipelineConfig:
    return PipelineConfig(
        model=MODEL,
        store_path=path,
        target_word_fraction=0.4,
        paragraph_window=0.05,
        sampling=SamplingConfig(temperature=1.0, top_p=0.95, seed=7),
        mismatched_letters=True,
        donor_seed=0,
        backend_factory="swf.pipeline:FakeBackend",
        donor_groups_path=ROOT / "annotations" / "tmas_prompt_groups.csv",
        editors_see_author_note=sees_note,
    )


def test_seeded_store_reuses_shared_stages_and_runs_only_note_stages(tmp_path, stories):
    source = make_config(tmp_path / "plain.jsonl", sees_note=False)
    run_pipeline(stories, FakeBackend(MODEL), source)
    target = make_config(tmp_path / "note.jsonl", sees_note=True)
    n = seed_note_store(source.store_path, target.store_path)
    seeded = [json.loads(line) for line in target.store_path.read_text().splitlines()]
    assert n == len(seeded) > 0 and {r["stage"] for r in seeded} == REUSED_STAGES
    backend = FakeBackend(MODEL)
    summary = run_pipeline(stories, backend, target)
    sent = [rid for call in backend.calls for rid in call]
    assert sent and all(rid.split("|")[2].endswith(SEES_NOTE_SUFFIX) for rid in sent)
    assert len(sent) == len(KEYS) * (3 + 6)  # three +note letters and six +note revisions per story
    assert summary.n_problems == 0


def test_seed_refuses_to_overwrite(tmp_path, stories):
    source = make_config(tmp_path / "plain.jsonl", sees_note=False)
    run_pipeline(stories, FakeBackend(MODEL), source)
    target = tmp_path / "note.jsonl"
    seed_note_store(source.store_path, target)
    with pytest.raises(FileExistsError):
        seed_note_store(source.store_path, target)


def test_seed_refuses_a_source_that_already_has_note_stages(tmp_path, stories):
    source = make_config(tmp_path / "note-src.jsonl", sees_note=True)
    run_pipeline(stories, FakeBackend(MODEL), replace(source))
    with pytest.raises(ValueError):
        seed_note_store(source.store_path, tmp_path / "out.jsonl")
