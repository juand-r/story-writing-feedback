"""Seed the store of a "+note" run from a finished run without the note (JD 2026-11-18).

In the "+note" condition the craft, creativity and meaning editors also see the author's note
(``editors_see_author_note = true``). Everything that does not depend on those three editors keeps
its stage name and its request (same prompt, same request id, same seed): the draft P0, the author's
note P1, the self-revision R1, the author's-aims letter E_author_note and the revisions that use it,
R5 and R5x. Copying those records into the new store makes the pipeline reuse them, so both
conditions are compared on the same drafts and only the ``+note`` stages are generated. Every try is
copied (word-salad letter tries, cut-off revision tries), so the store's history stays complete.
"""

import json
from pathlib import Path

from swf.pipeline import (
    STAGE_AUTHOR_NOTE,
    STAGE_CONTINUATION,
    STAGE_SELF_REVISION,
    stage_names,
)
from swf.prompts import Lens

_EDITORS, _MATCHED, _MISMATCHED = stage_names(editors_see_author_note=False)
REUSED_STAGES = {
    STAGE_CONTINUATION,
    STAGE_AUTHOR_NOTE,
    STAGE_SELF_REVISION,
    _EDITORS[Lens.AUTHOR_NOTE],
    _MATCHED[Lens.AUTHOR_NOTE],
    _MISMATCHED[Lens.AUTHOR_NOTE],
}
_NOTE_EDITORS, _NOTE_MATCHED, _NOTE_MISMATCHED = stage_names(editors_see_author_note=True)
NOTE_STAGES = (set(_NOTE_EDITORS.values()) | set(_NOTE_MATCHED.values()) | set(_NOTE_MISMATCHED.values())) - (
    REUSED_STAGES
)


def seed_note_store(source: Path, target: Path) -> int:
    """Copy the records of the reused stages from ``source`` into a new store ``target``.

    Args:
        source: Store of a finished run without the note (``editors_see_author_note = false``).
        target: New store for the "+note" run; must not exist.

    Returns:
        Number of records copied.

    Raises:
        FileExistsError: If ``target`` exists (never overwrite a store).
        ValueError: If ``source`` already holds "+note" records, or none of the reused stages.
    """
    if target.exists():
        raise FileExistsError(f"{target} exists; seeding never overwrites a store")
    lines = [line for line in source.read_text().splitlines() if line.strip()]
    records = [json.loads(line) for line in lines]
    if any(r["stage"] in NOTE_STAGES for r in records):
        raise ValueError(f"{source} already holds +note records; seed from a run without the note")
    kept = [line for line, r in zip(lines, records, strict=True) if r["stage"] in REUSED_STAGES]
    if not kept:
        raise ValueError(f"{source} holds none of the reused stages {sorted(REUSED_STAGES)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(line + "\n" for line in kept))
    return len(kept)
