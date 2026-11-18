"""Start a new result store from chosen stages of an existing one (e.g. reuse drafts and notes).

Usage (project root):
    .venv/bin/python scripts/copy_records.py --from outputs/canary-v1/gpt-5.5.jsonl \
        --to outputs/canary-v2/gpt-5.5.jsonl --stages P0,P1

Copies the lines byte for byte. Refuses to write over an existing store. Reuse is safe only when
the new run would build identical requests for those stages; the pipeline checks this: a stored
request that differs from the one it builds stops the run.
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="source", type=Path, required=True)
    parser.add_argument("--to", dest="target", type=Path, required=True)
    parser.add_argument("--stages", required=True, help="comma-separated stage names, e.g. P0,P1")
    args = parser.parse_args()
    if args.target.exists():
        raise SystemExit(f"{args.target} already exists; refusing to overwrite it")
    stages = set(args.stages.split(","))
    with open(args.source, encoding="utf-8") as handle:
        kept = [line for line in handle if line.strip() and json.loads(line)["stage"] in stages]
    if not kept:
        raise SystemExit(f"no records of stages {sorted(stages)} in {args.source}")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    with open(args.target, "w", encoding="utf-8") as handle:
        handle.writelines(kept)
    print(f"copied {len(kept)} records ({sorted(stages)}) from {args.source} to {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
