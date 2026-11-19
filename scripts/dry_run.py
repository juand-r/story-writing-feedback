"""Dry run of a config on a temporary copy of its store, with the fake backend (no model is called).

Lists which requests a real run would send now, by stage, and fails if a stored request differs from
the one the pipeline builds now. Used before submitting the "+note" run (2026-11-18) to confirm that
only the +note stages are new and the seeded records are reused unchanged.

Usage (project root): .venv/bin/python scripts/dry_run.py --config configs/full-validation-note/qwen3.8-27b.toml
"""

import argparse
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.data import load_tmas  # noqa: E402
from swf.pipeline import FakeBackend, load_config, run_pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    keys = (args.config.parent / "stories.txt").read_text().split(",")
    keys = [k.strip() for k in keys if k.strip()]
    stories = [s for s in load_tmas() if s.key in set(keys)]
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp) / "store.jsonl"
        if config.store_path.exists():
            shutil.copy(config.store_path, store)
        author, editor = FakeBackend(config.model), FakeBackend(config.editor.model if config.editor else config.model)
        run_pipeline(stories, author, replace(config, store_path=store), editor_backend=editor)
    sent = Counter(rid.split("|")[2] for backend in (author, editor) for call in backend.calls for rid in call)
    print(f"{args.config}: {len(stories)} stories; requests a real run would send now: {sum(sent.values())}")
    for stage, n in sorted(sent.items()):
        print(f"  {stage}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
