"""Tests for swf/donors.py: sampling donors without replacement under exclusion rules."""

from collections import Counter
from pathlib import Path

import pytest

from swf.data import load_tmas
from swf.donors import assign_donors, load_groups

GROUPS_CSV = Path(__file__).resolve().parent.parent / "annotations" / "tmas_prompt_groups.csv"


def test_without_groups_is_a_permutation_with_no_story_its_own_donor():
    keys = [f"s/{i}" for i in range(20)]
    donors = assign_donors(keys, seed=3)
    assert sorted(donors) == sorted(keys)
    assert sorted(donors.values()) == sorted(keys)  # without replacement: each story donates once
    assert all(key != donor for key, donor in donors.items())
    assert donors == assign_donors(list(reversed(keys)), seed=3)  # input order does not matter
    assert donors != assign_donors(keys, seed=4)
    assert assign_donors(["a", "b"], seed=0) == {"a": "b", "b": "a"}


def test_groups_exclude_the_whole_group():
    groups = {f"{g}{i}": g for g in "abc" for i in range(4)}
    donors = assign_donors(list(groups), seed=1, groups=groups)
    assert sorted(donors.values()) == sorted(groups)
    assert all(groups[key] != groups[donor] for key, donor in donors.items())


def test_groups_matter():
    """Without the group rule, the same seed would give some same-group donors on these keys."""
    groups = {f"{g}{i}": g for g in "abc" for i in range(4)}
    same_group = [
        sum(groups[k] == groups[d] for k, d in assign_donors(list(groups), seed=s).items()) for s in range(20)
    ]
    assert any(n > 0 for n in same_group)


def test_impossible_and_bad_inputs_fail_loudly():
    with pytest.raises(ValueError, match="more than half|holds"):
        assign_donors(["a1", "a2", "a3", "b1"], seed=0, groups={"a1": "a", "a2": "a", "a3": "a", "b1": "b"})
    with pytest.raises(ValueError, match="no group"):
        assign_donors(["a1", "b1"], seed=0, groups={"a1": "a"})
    with pytest.raises(ValueError):
        assign_donors(["a"], seed=0)
    with pytest.raises(ValueError):
        assign_donors(["a", "a"], seed=0)


def test_tmas_group_file_covers_every_story_once():
    groups = load_groups(GROUPS_CSV)
    keys = {story.key for story in load_tmas()}
    assert set(groups) == keys and len(groups) == 230
    sizes = Counter(groups[k] for k in keys if k.startswith("test/"))
    assert sizes.most_common(1)[0][1] <= 11  # largest test-split group, so the rule is satisfiable
    # Spot checks against the prompts, read by hand.
    assert groups["test/example_035"] == "dropping-a-facade"  # sits among the haunted stories
    assert groups["train/example_068"] == "revenge-not-needed"
    assert groups["test/example_000"] == groups["validation/example_008"] == "mythology"


def test_whole_test_split_gets_valid_donors():
    groups = load_groups(GROUPS_CSV)
    keys = [k for k in groups if k.startswith("test/")]
    donors = assign_donors(keys, seed=0, groups=groups)
    assert sorted(donors.values()) == sorted(keys)
    assert all(groups[k] != groups[d] for k, d in donors.items())


def test_load_groups_rejects_bad_files(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("story_key,prompt_group\na,x\na,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        load_groups(bad)
    bad.write_text("key,group\na,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        load_groups(bad)
