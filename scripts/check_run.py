"""Check one model's result store against the red-team pass criteria (see swf/checks.py).

Usage (project root):
    .venv/bin/python scripts/check_run.py --config configs/canary/llama-3.1-8b.toml \
        --story-keys "$(cat configs/canary/stories.txt)" --max-model-len 32768 [--report out.md]

--max-model-len is required for open (vLLM) models. Exit code 1 if any hard check fails.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swf.checks import check_store, load_records  # noqa: E402
from swf.pipeline import load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--story-keys", required=True, help="comma-separated: the stories the run should cover")
    parser.add_argument("--max-model-len", type=int, help="open (vLLM) models: the server's expected context length")
    parser.add_argument("--report", type=Path, help="also write the report to this file")
    args = parser.parse_args()

    config = load_config(args.config)
    if "base_url" in config.backend_args and args.max_model_len is None:
        parser.error("--max-model-len is required for an open (vLLM) model")
    result = check_store(config, load_records(config.store_path), args.story_keys.split(","), args.max_model_len)
    report = "\n".join(result.lines)
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report + "\n", encoding="utf-8")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
