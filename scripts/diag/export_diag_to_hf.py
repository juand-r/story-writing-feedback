"""Upload the Qwen word-salad diagnosis re-runs to HuggingFace, then read them back.

One row per re-run answer (all gen-*.jsonl files); the full answer text, uncut except by the
diagnosis's own 4,096-token cap (recorded in finish_reason). The scoring files, the environment
comparison and summary.md go under extras/.

Run with the RACA tools venv (project root):
    /home/jdr/raca/.tools-venv/bin/python scripts/diag/export_diag_to_hf.py --dir outputs/diag-qwen-degeneration
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from datasets import Dataset, load_dataset
from hf_utility import push_dataset_to_hub
from hf_utility.config import get_org
from hf_utility.upload import _generate_readme, upload_file_to_repo
from key_handler import KeyHandler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swf.degeneration import is_degenerate, min_function_word_share, min_short_window_share  # noqa: E402

EXPERIMENT = "story-writing-feedback"
DATASET = "story-writing-feedback-diag-qwen-degeneration"
REPO_URL = "https://github.com/juand-r/story-writing-feedback"
# The two scoring files are ~8.5 MB each (per-token probabilities of 19 answers); hf_utility's
# default limit for extra files is 2 MiB.
EXTRA_MAX_BYTES = 20 * 1024 * 1024
LICENSE = "cc-by-4.0"  # prompts contain Tell Me A Story text (CC-BY 4.0)
MODEL = "Qwen/Qwen3.8-27B @ 37561816e66b5b9153b1b64c10968c18c1e6f4a0 (bf16, vLLM 0.19.1, TP 2 on A40)"
DESCRIPTION = (
    "Diagnosis of Qwen3.8-27B word salad in canary v2: the 16 failed prompts re-run under six "
    "settings. Result: about 8-12% word salad at temperature 1.2 whatever the server setup (stricter test "
    "of 2026-11-18); 0/130 at Qwen's "
    "recommended thinking-off settings. Summary in extras/summary.md; plan and decision in docs/run-settings.md."
)
JOBS = "mll:127723 (main), 127724 (one at a time), 127725 (--enforce-eager), 127782 (transformers 5.8.0)"
COLUMNS = {
    "condition": "Re-run setting: t1.2-c8 = temperature 1.2, top-p 0.95, 8 requests at once (as in canary v2); "
    "t1.2-c1 = same, one at a time; t1.2-eager-c8 = server with --enforce-eager; t1.2-tf58-c8 = server in the "
    "transformers 5.8.0 environment; rec-c16 = 0.7 / top-p 0.8 / top-k 20; rec-pp1.5-c16 = same + presence "
    "penalty 1.5 (Qwen's recommended thinking-off settings, adopted 2026-11-18)",
    "request_id": "Canary-v2 request whose prompt is re-run (story|author|stage[|donor=..][|editor=..])",
    "sample": "Sample index within (request_id, condition)",
    "seed": "Per-sample seed sent to vLLM",
    "input_has_salad": "True if the prompt itself already contains word salad (Qwen diagnosis: revisions of the "
    "degenerate story-010 draft; always False for the Llama drafts)",
    "model_response": "Full answer text from the model named in the metadata (Qwen: thinking off), capped at the "
    "diagnosis's token limit (4,096 for Qwen, 8,192 for Llama; finish_reason 'length' = hit it)",
    "salad": "Word salad by swf.degeneration.is_degenerate, recomputed at upload: a 200-word stretch under 15% "
    "function words or a 50-word stretch under 9% (the stricter test of 2026-11-18)",
    "min_short_window_share": "Lowest share of function words over 50-word windows "
    "(0-1; lowest known-good text 0.10, word salad <= 0.08)",
    "min_function_word_share": "Lowest share of function words over 200-word windows (0-1; normal prose ~0.4)",
    "finish_reason": "vLLM finish reason ('length' = hit the diagnosis's token cap, see max_tokens in `sent`)",
    "completion_tokens": "Answer length in tokens",
    "sent": "JSON of every request parameter sent except the messages",
    "seconds": "Wall-clock seconds for the request",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, required=True)
    # Defaults: the Qwen diagnosis. The Llama settings diagnosis (2026-11-18) passes its own.
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--job-id", default=JOBS)
    parser.add_argument("--description", default=DESCRIPTION)
    parser.add_argument("--condition-doc", help="column description for `condition` (default: the Qwen conditions)")
    parser.add_argument("--request-doc", help="column description for `request_id` (default: Qwen's)")
    args = parser.parse_args()
    KeyHandler.set_env_key()
    rows = []
    for path in sorted(args.dir.glob("gen-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows.append(
                {
                    "condition": r["condition"],
                    "request_id": r["request_id"],
                    "sample": r["sample"],
                    "seed": r["seed"],
                    "input_has_salad": r["input_has_salad"],
                    "model_response": r["text"],
                    "salad": is_degenerate(r["text"]),
                    "min_short_window_share": round(min_short_window_share(r["text"]), 4),
                    "min_function_word_share": round(min_function_word_share(r["text"]), 4),
                    "finish_reason": r["finish_reason"],
                    "completion_tokens": r["completion_tokens"],
                    "sent": json.dumps(r["sent"]),
                    "seconds": r["seconds"],
                }
            )
    if not rows:
        raise SystemExit(f"no gen-*.jsonl rows in {args.dir}")
    columns = dict(COLUMNS)
    if args.condition_doc:
        columns["condition"] = args.condition_doc
    if args.request_doc:
        columns["request_id"] = args.request_doc
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dataset = Dataset.from_list(rows)
    metadata = {
        "script_name": "scripts/diag/qwen_degeneration.py (jobs: scripts/diag/qwen_diag_job.sh)",
        "model": args.model,
        "description": args.description,
        "experiment_name": EXPERIMENT,
        "job_id": args.job_id,
        "cluster": "mll",
        "artifact_status": "final",
        "canary": False,
        "code": f"{REPO_URL} @ {commit}",
        "input_datasets": ["google-deepmind/tell_me_a_story (CC-BY 4.0)", "latkes/story-writing-feedback-canary-v2-*"],
        "hyperparameters": {
            "max_tokens": sorted({json.loads(r["sent"])["max_tokens"] for r in rows}),
            "see_column": "sent",
        },
    }
    tags = [EXPERIMENT, "diagnosis"]
    readme = _generate_readme(dataset, args.dataset, metadata, tags, get_org(), columns).replace(
        "license: mit", f"license: {LICENSE}", 1
    )
    if f"license: {LICENSE}" not in readme:
        raise SystemExit("could not set the dataset licence in the README")
    repo_id = push_dataset_to_hub(
        dataset=dataset,
        dataset_name=args.dataset,
        metadata=metadata,
        tags=tags,
        column_descriptions=columns,
        readme=readme,
    )
    back = load_dataset(repo_id, split="train")
    if len(back) != len(rows):
        raise SystemExit(f"read back {len(back)} rows, uploaded {len(rows)}")
    key = lambda r: (r["condition"], r["request_id"], r["sample"])  # noqa: E731
    uploaded = {key(r): r["model_response"] for r in rows}
    bad = [key(r) for r in back if uploaded[key(r)] != r["model_response"]]
    if bad:
        raise SystemExit(f"{len(bad)} responses differ after reading back, e.g. {bad[:3]}")
    if not (args.dir / "summary.md").exists():
        raise SystemExit(f"{args.dir / 'summary.md'} missing: run the analysis script first")
    extras = (
        sorted(args.dir.glob("score-*.jsonl"))
        + sorted(args.dir.glob("hf-view-*.json"))
        + [args.dir / "summary.md"]
        + sorted(args.dir.glob("probe-*"))  # first-token probe (2026-11-18), when present
    )
    for extra in extras:
        url = upload_file_to_repo(args.dataset, str(extra), f"extras/{extra.name}", max_size_bytes=EXTRA_MAX_BYTES)
        print(f"uploaded {extra} -> {url}")
    print(f"OK: {len(rows)} rows in https://huggingface.co/datasets/{repo_id}, verified by reading back")
    return 0


if __name__ == "__main__":
    sys.exit(main())
