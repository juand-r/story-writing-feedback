"""Tests for swf/checks.py: the gate a run must pass before its outputs are analysed."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from swf.checks import check_store
from swf.data import load_tmas
from swf.pipeline import EDITOR_STAGES, FakeBackend, PipelineConfig, SamplingConfig, request_id, run_pipeline
from swf.prompts import Lens

MODEL = "fake-model"
ROOT = Path(__file__).resolve().parent.parent
CANARY_KEYS = (ROOT / "configs" / "canary" / "stories.txt").read_text().strip().split(",")


@pytest.fixture(scope="module")
def canary_stories():
    return [s for s in load_tmas(splits=("test",)) if s.key in CANARY_KEYS]


def make_config(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        model=MODEL,
        store_path=tmp_path / "store.jsonl",
        target_word_fraction=0.4,
        paragraph_window=0.05,
        sampling=SamplingConfig(temperature=1.2, top_p=0.95, seed=20261117),
        mismatched_letters=True,
        donor_seed=0,
        backend_factory="swf.pipeline:FakeBackend",
        donor_groups_path=ROOT / "annotations" / "tmas_prompt_groups.csv",
    )


def run(tmp_path, stories, **fake_kwargs):
    config = make_config(tmp_path)
    run_pipeline(stories, FakeBackend(MODEL, **fake_kwargs), config)
    records = [json.loads(line) for line in open(config.store_path) if line.strip()]
    return config, records


def test_clean_run_passes(tmp_path, canary_stories):
    config, records = run(tmp_path, canary_stories)
    result = check_store(config, records, CANARY_KEYS)
    assert result.passed, result.hard
    assert len(records) == 75


def test_wrong_seed_is_caught_and_every_wrong_key_listed(tmp_path, canary_stories):
    config, records = run(tmp_path, canary_stories)
    records[0]["result"]["extra"]["sent_params"]["seed"] = 20261117  # the base seed, not the per-request seed
    records[0]["result"]["extra"]["sent_params"]["temperature"] = 1.0
    result = check_store(config, records, CANARY_KEYS)
    assert len(result.hard) == 1 and "seed=" in result.hard[0] and "temperature=" in result.hard[0]


def test_one_failed_letter_is_allowed_and_its_revisions_excused(tmp_path, canary_stories):
    bad = request_id("test/example_010", MODEL, EDITOR_STAGES[Lens.CRAFT])
    config, records = run(tmp_path, canary_stories, no_letter_ids=frozenset({bad}))
    result = check_store(config, records, CANARY_KEYS)
    assert result.passed, result.hard
    assert any("not run because their letter failed" in line for line in result.lines)


def test_too_many_failed_letters_fail(tmp_path, canary_stories):
    bad = frozenset(request_id(k, MODEL, EDITOR_STAGES[Lens.CRAFT]) for k in CANARY_KEYS)  # 5 of 20 letters
    config, records = run(tmp_path, canary_stories, no_letter_ids=bad)
    result = check_store(config, records, CANARY_KEYS)
    assert any("exceed" in h for h in result.hard)


def test_missing_story_and_missing_stage_fail(tmp_path, canary_stories):
    config, records = run(tmp_path, canary_stories[:4])
    absent = ({s.key for s in canary_stories} - {s.key for s in canary_stories[:4]}).pop()
    assert any(h.startswith(f"{absent}: missing stages") for h in check_store(config, records, CANARY_KEYS).hard)
    config, records = run(tmp_path / "b", canary_stories)
    kept = [r for r in records if not (r["story_key"] == "test/example_020" and r["stage"] == "R4")]
    assert any("test/example_020: missing stages ['R4']" in h for h in check_store(config, kept, CANARY_KEYS).hard)


def test_open_model_thinking_and_context_length(tmp_path, canary_stories):
    config, records = run(tmp_path, canary_stories)
    config = replace(config, backend_args={"base_url": "http://x/v1"})
    for r in records:
        r["result"]["extra"]["server_max_model_len"] = 32768
    assert check_store(config, records, CANARY_KEYS, max_model_len=32768).passed
    records[3]["result"]["reasoning"] = "Let me think..."
    hard = check_store(config, records, CANARY_KEYS, max_model_len=32768).hard
    assert len(hard) == 1 and "thinking text" in hard[0]
    assert any("max_model_len" in h for h in check_store(config, records, CANARY_KEYS, max_model_len=65536).hard)


def test_single_unchanged_revision_is_soft_but_all_unchanged_is_hard(tmp_path, canary_stories):
    config, records = run(tmp_path, canary_stories)
    drafts = {r["story_key"]: r["result"]["text"] for r in records if r["stage"] == "P0"}
    for r in records:
        if r["story_key"] == "test/example_030" and r["stage"] == "R2x":
            r["result"]["text"] = drafts["test/example_030"]
    result = check_store(config, records, CANARY_KEYS)
    assert result.passed and any("unchanged from the draft" in line for line in result.lines)
    for r in records:
        if r["story_key"] == "test/example_030" and r["stage"].startswith("R"):
            r["result"]["text"] = drafts["test/example_030"]
    assert any("every revision is unchanged" in h for h in check_store(config, records, CANARY_KEYS).hard)


def test_word_salad_is_a_hard_failure(tmp_path, canary_stories):
    from swf.checks import min_function_word_share

    prose = "She walked to the door and looked out at the rain, and then she sat down again. " * 30
    salad = "Belgium imminent escalating cocktail Mist imaginable intoxic redirected tones vocabulary " * 40
    assert min_function_word_share(prose) > 0.3
    assert min_function_word_share(prose + salad) < 0.05
    config, records = run(tmp_path, canary_stories)
    records[0]["result"]["text"] += " " + salad
    hard = check_store(config, records, CANARY_KEYS).hard
    assert len(hard) == 1 and "degenerate text" in hard[0]


QWEN_REC = SamplingConfig(
    temperature=0.7, top_p=0.8, seed=20261117, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
)


def test_new_sampling_settings_pass_when_sent_and_fail_when_missing(tmp_path, canary_stories):
    config = replace(make_config(tmp_path), sampling=QWEN_REC)
    run_pipeline(canary_stories, FakeBackend(MODEL), config)
    records = [json.loads(line) for line in open(config.store_path) if line.strip()]
    assert check_store(config, records, CANARY_KEYS).passed
    sent = records[0]["result"]["extra"]["sent_params"]
    assert sent["presence_penalty"] == 1.5 and sent["extra_body"] == {
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }
    del records[0]["result"]["extra"]["sent_params"]["presence_penalty"]
    records[1]["result"]["extra"]["sent_params"]["extra_body"]["top_k"] = 40
    result = check_store(config, records, CANARY_KEYS)
    assert len(result.hard) == 2
    assert "presence_penalty=None" in result.hard[0] and "extra_body=" in result.hard[1]


def test_stray_extra_body_is_caught_when_config_sets_none(tmp_path, canary_stories):
    config, records = run(tmp_path, canary_stories)
    records[0]["result"]["extra"]["sent_params"]["extra_body"] = {"top_k": 20}  # config sets no extra_body
    result = check_store(config, records, CANARY_KEYS)
    assert len(result.hard) == 1 and "extra_body=" in result.hard[0]


def test_letters_with_other_scripts_are_listed(tmp_path, canary_stories):
    from swf.checks import foreign_chars

    assert foreign_chars("«quoted» — “fine” … café") == 0
    assert foreign_chars("plain 送料 text") == 2
    config, records = run(tmp_path, canary_stories)
    letter = next(r for r in records if r["stage"].startswith("E_"))
    letter["result"]["text"] += " Pregnancy送料 Schoolindirizzo肠"
    result = check_store(config, records, CANARY_KEYS)
    report = "\n".join(result.lines)
    assert "non-Latin scripts (CJK, Cyrillic, Arabic, ...): 1" in report and letter["request_id"] in report


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Revised Part Two:\n\nShe left.", True),
        ("Here is the revised Part Two, incorporating the editor's suggestions:\n\nShe left.", True),
        ("Here's the revised Part Two, approximately 643 words long.", True),
        ("Given the editor's suggestions and the context of your story, I will revise Part Two.", True),
        ("Sure, here it is.", True),
        ("Lily didn't move. She didn't look away.", False),
        ("Sure enough, the rain came.", False),
        ('"Here is your coffee," she said.', False),
        ("Dave stood frozen in the darkness:", False),
        ("I will never forget that night.", False),
    ],
)
def test_opens_with_remark(text, expected):
    from swf.checks import opens_with_remark

    assert opens_with_remark(text) is expected


def test_revision_opening_with_a_remark_is_listed(tmp_path, canary_stories):
    config, records = run(tmp_path, canary_stories)
    revision = next(r for r in records if r["stage"] == "R2")
    revision["result"]["text"] = "Here is the revised Part Two:\n\n" + revision["result"]["text"]
    report = "\n".join(check_store(config, records, CANARY_KEYS).lines)
    assert "open with a remark or label: 1" in report and revision["request_id"] in report


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "*(A note before the revision: the editor's letter seems to be written for a different manuscript.)*\n\nX.",
            True,
        ),
        ("Based on the editor's letter, it appears that the story has shifted.", True),
        ("After reviewing the editor's letter and my draft, I have decided to keep most of it.", True),
        ("**Revised Part Two**\n\nShe left.", True),
        ("Editor's letter primarily focuses on a different story.", True),
        ("The letter lay on the table, unopened.", False),
        ("After reading the letter twice, Dave burned it.", False),
    ],
)
def test_opens_with_remark_widened(text, expected):
    from swf.checks import opens_with_remark

    assert opens_with_remark(text) is expected


def test_closing_remarks_and_repeated_paragraphs():
    from swf.checks import closes_with_remark, repeated_paragraphs

    story = "She walked to the door and looked out at the rain for a long time, thinking of him."
    assert closes_with_remark(story + "\n\nIn this revised version, I've tried to keep the tone of the original.")
    assert closes_with_remark(
        story + "\n\nI made the following changes:\n\n*   I tightened the pacing.\n*   I cut a scene."
    )
    assert closes_with_remark(story + "\n\nThese revisions aim to create a more nuanced portrayal.")
    assert not closes_with_remark(story + "\n\nThe story of Diamond is one of hope and determination.")
    assert not closes_with_remark(story + '\n\n"I made the following decision," he said, "to stay."')
    paragraph = " ".join(
        ["As she looked out the window, watching the sun set over a new landscape, she felt calm."] * 3
    )
    other = " ".join(["The kitchen smelled of bread and coffee, and the radio played an old song from her youth."] * 3)
    assert repeated_paragraphs("\n\n".join([paragraph, other, paragraph, other])) == 2
    assert repeated_paragraphs("\n\n".join([paragraph, other])) == 0
