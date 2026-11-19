"""Seed the stores of a "+note" run from the finished full run (JD 2026-11-18; see swf/seed.py).

Usage (project root):
    .venv/bin/python scripts/seed_note_store.py --source-run full-validation --target-run full-validation-note \
        --models qwen3.8-27b gemma-4-31b llama-3.1-8b opus-5.5
Then submit as usual with RUN=<target run>; scripts/run/submit_mll.sh uploads the seeded stores.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.seed import REUSED_STAGES, seed_note_store  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--target-run", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()
    for model in args.models:
        source = Path("outputs") / args.source_run / f"{model}.jsonl"
        target = Path("outputs") / args.target_run / f"{model}.jsonl"
        n = seed_note_store(source, target)
        print(f"{model}: copied {n} records ({sorted(REUSED_STAGES)}) from {source} to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
