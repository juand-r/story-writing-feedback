"""Upload one model's result store to HuggingFace (one config per model), then read it back.

Run with the RACA tools venv (it has hf_utility and datasets), never inside a vLLM process:
    /home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py \
        --store outputs/canary-v1/llama-3.1-8b.jsonl --dataset story-writing-feedback-canary-v1 \
        --config-name llama-3.1-8b --config-file configs/canary/llama-3.1-8b.toml \
        --job-id spark:local --cluster spark --status partial --canary

Every record becomes one row with the full prompt and the full, unmodified response
(column `model_response`); nothing is truncated. After upload the rows are loaded back
from the Hub and compared with the store (row count and every response text).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from datasets import Dataset, load_dataset
from hf_utility import push_dataset_to_hub
from key_handler import KeyHandler

EXPERIMENT = "story-writing-feedback"
REPO_URL = "https://github.com/juand-r/story-writing-feedback"

COLUMNS = {
    "request_id": "Unique id: '<story_key>|<model>|<stage>[|donor=<story_key>]'",
    "story_key": "Tell Me A Story story: '<split>/<example_id>'",
    "stage": "P0 = draft (continuation); P1 = author's note; E_<lens> = editor; R1 = self-revision; "
    "R2-R5 = revision with the craft/creativity/hermeneutic/author-note letter about this story; "
    "R2x-R5x = same, with the letter about the donor story; '+note' = editors also saw the author's note",
    "lens": "Editor type for editor stages and letter revisions (craft, creativity, hermeneutic, author_note)",
    "donor_story_key": "For R2x-R5x: the story whose letter was used (sampled without replacement, outside "
    "the story's own prompt group)",
    "status": "ok | truncated (stopped at the output limit; never used downstream) | failed",
    "failure_reason": "Why a record is not ok, else empty",
    "model": "Model id as reported by the API or vLLM server",
    "system_prompt": "System message sent (empty if none)",
    "user_prompt": "User message sent, in full",
    "model_response": "The model's full answer text, unmodified",
    "reasoning": "Thinking text returned separately by the API/server (empty if none)",
    "finish_reason": "stop | length | refusal ...",
    "prompt_tokens": "Prompt tokens",
    "completion_tokens": "Completion tokens",
    "sent_params": "JSON: every request parameter sent except the messages (temperature, top_p, seed, effort, ...)",
    "checks": "JSON: automatic checks (editor: extracted LETTER, headings, quotation matches; revision: length)",
    "extra": "JSON: backend metadata (server max_model_len, model revision, response id, ...)",
}


def to_rows(store: Path) -> list[dict]:
    """One row per stored record; nested fields as JSON strings."""
    rows = []
    for line in open(store, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        res = r["result"]
        req = res["request"]
        rows.append(
            {
                "request_id": r["request_id"],
                "story_key": r["story_key"],
                "stage": r["stage"],
                "lens": r["lens"] or "",
                "donor_story_key": r["donor_story_key"] or "",
                "status": r["status"],
                "failure_reason": r["failure_reason"] or "",
                "model": res["model"],
                "system_prompt": req["system"] or "",
                "user_prompt": req["user"],
                "model_response": res["text"],
                "reasoning": res["reasoning"] or "",
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "sent_params": json.dumps(res["extra"].get("sent_params", {}), ensure_ascii=False),
                "checks": json.dumps(r["checks"], ensure_ascii=False),
                "extra": json.dumps(res["extra"], ensure_ascii=False),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--dataset", required=True, help="dataset name, must start with the experiment slug")
    parser.add_argument("--config-name", required=True, help="one config per model, e.g. llama-3.1-8b")
    parser.add_argument("--config-file", type=Path, required=True, help="the run config, stored in the README")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--cluster", required=True)
    parser.add_argument("--status", choices=("partial", "final"), required=True)
    parser.add_argument("--canary", action="store_true")
    args = parser.parse_args()
    if not args.dataset.startswith(EXPERIMENT):
        raise SystemExit(f"dataset name must start with {EXPERIMENT!r}")

    KeyHandler.set_env_key()
    rows = to_rows(args.store)
    if not rows:
        raise SystemExit(f"{args.store} has no records")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    repo_id = push_dataset_to_hub(
        dataset=Dataset.from_list(rows),
        dataset_name=args.dataset,
        config_name=args.config_name,
        metadata={
            "script_name": "scripts/export_run_to_hf.py (pipeline: python -m swf.pipeline)",
            "model": rows[0]["model"],
            "description": "Story-writing feedback: draft, author's note, four editor letters and revisions "
            "(self, matched letter, mismatched letter) for Tell Me A Story continuations. Full prompts and "
            "full responses.",
            "experiment_name": EXPERIMENT,
            "job_id": args.job_id,
            "cluster": args.cluster,
            "artifact_status": args.status,
            "canary": args.canary,
            "code": f"{REPO_URL} @ {commit}",
            "run_config": args.config_file.read_text(encoding="utf-8"),
            "input_datasets": ["google-deepmind/tell_me_a_story (CC-BY 4.0)"],
        },
        tags=[EXPERIMENT, "canary" if args.canary else "run", args.config_name],
        column_descriptions=COLUMNS,
    )
    back = load_dataset(repo_id, args.config_name, split="train")
    if len(back) != len(rows):
        raise SystemExit(f"read back {len(back)} rows, uploaded {len(rows)}")
    uploaded = {r["request_id"]: r["model_response"] for r in rows}
    mismatched = [r["request_id"] for r in back if uploaded[r["request_id"]] != r["model_response"]]
    if mismatched:
        raise SystemExit(f"{len(mismatched)} responses differ after reading back, e.g. {mismatched[:3]}")
    print(f"OK: {len(rows)} rows in https://huggingface.co/datasets/{repo_id} (config {args.config_name}), verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
