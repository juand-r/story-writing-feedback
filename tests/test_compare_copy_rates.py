"""compare_copy_rates groups the "+note" revision stages like their plain counterparts (red-team 2026-11-18)."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ccr", ROOT / "scripts" / "compare_copy_rates.py")
ccr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ccr)


def record(stage: str, text: str) -> dict:
    return {"stage": stage, "story_key": "s", "status": "ok", "result": {"text": text}, "checks": {}}


def test_mismatched_note_stages_count_as_mismatched(tmp_path):
    draft = "The cat sat on the mat and looked at the door for a long time."
    rows = [record("P0", draft), record("R1", draft), record("R2+note", "Something else entirely happens here now.")]
    rows += [record("R2x+note", draft), record("R5x", draft)]
    store = tmp_path / "s.jsonl"
    store.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = ccr.rates(store)
    assert out["mismatched"].startswith("2/2 near") and out["matched"].startswith("0/1 near")


def test_lens_stages_only_leaves_out_shared_stages(tmp_path):
    draft = "The cat sat on the mat and looked at the door for a long time."
    rows = [record("P0", draft), record("R1", draft), record("R5x", draft), record("R2x+note", draft)]
    store = tmp_path / "s.jsonl"
    store.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = ccr.rates(store, lens_stages_only=True)
    assert out["R1"] == "-" and out["mismatched"].startswith("1/1 near")
