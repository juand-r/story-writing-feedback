"""Choose, for each story, a donor story whose editor letters it receives (mismatched-letter control).

Method: sampling without replacement. Every story gets exactly one donor and every
story is a donor exactly once (a random permutation of the stories), subject to
an exclusion rule:

* always: a story is never its own donor;
* optionally: a story never receives a donor from its own *group*.

What a "group" is depends on the dataset. For Tell Me A Story it is the writing
prompt the story answered (``annotations/tmas_prompt_groups.csv``, labelled by
hand), because two stories written to the same prompt can share a premise and a
letter about one could partly fit the other. Other datasets supply their own
CSV with the same two columns, or no groups at all.

The permutation is found by rejection sampling: shuffle, check the exclusion
rule, reshuffle. The result depends only on the set of story keys, the groups
and the seed.
"""

import csv
import random
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

STORY_KEY_COLUMN = "story_key"
GROUP_COLUMN = "prompt_group"
MAX_SHUFFLE_ATTEMPTS = 1_000_000
MIN_STORIES = 2


def load_groups(path: Path) -> dict[str, str]:
    """Read a story -> group mapping from a CSV with columns ``story_key`` and ``prompt_group``.

    Args:
        path: CSV file.

    Returns:
        Mapping from story key to group label.

    Raises:
        ValueError: If the columns are wrong, a key repeats, or a value is empty.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != [STORY_KEY_COLUMN, GROUP_COLUMN]:
            raise ValueError(f"{path}: expected columns {[STORY_KEY_COLUMN, GROUP_COLUMN]}, got {reader.fieldnames}")
        groups: dict[str, str] = {}
        for line_number, row in enumerate(reader, start=2):
            key, group = row[STORY_KEY_COLUMN].strip(), row[GROUP_COLUMN].strip()
            if not key or not group:
                raise ValueError(f"{path}:{line_number}: empty story key or group")
            if key in groups:
                raise ValueError(f"{path}:{line_number}: story key {key!r} appears twice")
            groups[key] = group
    return groups


def assign_donors(keys: list[str], seed: int, groups: Mapping[str, str] | None = None) -> dict[str, str]:
    """Give each story a donor by sampling without replacement, excluding itself (and its group).

    Args:
        keys: Story keys in the run (at least two, all distinct). Their order does not matter.
        seed: Random seed.
        groups: Optional story key -> group label. If given, a story never receives a
            donor from its own group, and every key must have a group.

    Returns:
        Mapping story key -> donor story key; every key appears exactly once as a donor.

    Raises:
        ValueError: On duplicate or too few keys, a key without a group, or when no valid
            assignment exists (one group holds more than half of the stories).
        RuntimeError: If no valid assignment is found within ``MAX_SHUFFLE_ATTEMPTS`` shuffles.
    """
    ordered = sorted(keys)
    if len(set(ordered)) != len(ordered):
        raise ValueError("story keys must be distinct")
    if len(ordered) < MIN_STORIES:
        raise ValueError(f"need at least {MIN_STORIES} stories to assign donors")

    if groups is None:
        label = {key: key for key in ordered}  # each story is its own group: only self is excluded
    else:
        missing = [key for key in ordered if key not in groups]
        if missing:
            raise ValueError(f"{len(missing)} stories have no group, e.g. {missing[:3]}")
        label = {key: groups[key] for key in ordered}
        largest_group, largest_size = Counter(label.values()).most_common(1)[0]
        # A permutation that maps no story into its own group exists exactly when
        # no group holds more than half of the stories.
        if 2 * largest_size > len(ordered):
            raise ValueError(
                f"group {largest_group!r} holds {largest_size} of {len(ordered)} stories; "
                "no assignment can give all of them a donor from another group"
            )

    rng = random.Random(seed)
    for _ in range(MAX_SHUFFLE_ATTEMPTS):
        donors = ordered[:]
        rng.shuffle(donors)
        if all(label[own] != label[donor] for own, donor in zip(ordered, donors, strict=True)):
            return dict(zip(ordered, donors, strict=True))
    raise RuntimeError(f"no valid donor assignment found in {MAX_SHUFFLE_ATTEMPTS} shuffles")
