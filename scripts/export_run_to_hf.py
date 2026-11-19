"""Upload one model's result store to HuggingFace (one dataset per model), then read it back.

Run with the RACA tools venv (it has hf_utility and datasets), never inside a vLLM process:
    /home/jdr/raca/.tools-venv/bin/python scripts/export_run_to_hf.py \
        --store outputs/canary-v1/llama-3.1-8b.jsonl --dataset story-writing-feedback-canary-v1-llama-3.1-8b \
        --config-file configs/canary/llama-3.1-8b.toml \
        --job-id spark:local --cluster spark --status partial --canary

Every record becomes one row with the full prompt and the full, unmodified response
(column `model_response`); nothing is truncated. After upload the rows are loaded back
from the Hub and compared with the store (row count and every response text).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from datasets import Dataset, load_dataset
from hf_utility import push_dataset_to_hub
from hf_utility.config import get_org
from hf_utility.upload import _generate_readme, upload_file_to_repo
from key_handler import KeyHandler

EXPERIMENT = "story-writing-feedback"
# Columns that are empty in every row by design: thinking is off for the open models, the
# OpenAI Chat Completions API returns no reasoning text, Opus thinking text is "omitted"; and a
# clean run has no failures. hf_utility refuses all-empty columns unless told otherwise.
EXPECTED_EMPTY_COLUMNS = {"reasoning", "failure_reason"}
LICENSE = "cc-by-4.0"  # the Tell Me A Story texts in the prompts are CC-BY 4.0
REPO_URL = "https://github.com/juand-r/story-writing-feedback"

COLUMNS = {
    "request_id": "Unique id: '<story_key>|<author model>|<stage>[|donor=<story_key>][|attempt=<n>]"
    "[|editor=<editor model>]' "
    "(attempt=2, 3: a word-salad letter written again, discarded try has status failed; or a revision "
    "cut off by the length limit written again with a new seed, cut-off try has status truncated)",
    "story_key": "Tell Me A Story story: '<split>/<example_id>'",
    "stage": "P0 = draft (continuation); P1 = author's note; E_<lens> = editor; R1 = self-revision; "
    "R2-R5 = revision with the craft/creativity/hermeneutic/author-note letter about this story; "
    "R2x-R5x = same, with the letter about the donor story; '+note' = editors also saw the author's note",
    "lens": "Editor type for editor stages and letter revisions (craft, creativity, hermeneutic, author_note)",
    "role": "author (the model being tested) or editor (the fixed editor model that wrote the letter)",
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
                "role": r.get("role", "author"),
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
    parser.add_argument(
        "--dataset", required=True, help="dataset name (one per model), must start with the experiment slug"
    )
    parser.add_argument("--config-file", type=Path, required=True, help="the run config, stored in the README")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--cluster", required=True)
    parser.add_argument("--status", choices=("partial", "final"), required=True)
    parser.add_argument("--canary", action="store_true")
    parser.add_argument(
        "--extra-file",
        type=Path,
        action="append",
        default=[],
        help="also upload this file into the dataset repo under extras/ (check report, measure CSVs); repeatable",
    )
    parser.add_argument(
        "--server-args-file", type=Path, help="vLLM server command log (logs/*.args), stored in the metadata"
    )
    parser.add_argument(
        "--description-note", default="", help="appended to the dataset description (e.g. reused rows, trial settings)"
    )
    args = parser.parse_args()
    if not args.dataset.startswith(EXPERIMENT):
        raise SystemExit(f"dataset name must start with {EXPERIMENT!r}")

    KeyHandler.set_env_key()
    rows = to_rows(args.store)
    if not rows:
        raise SystemExit(f"{args.store} has no records")
    empty = {col for col in rows[0] if isinstance(rows[0][col], str) and all(not r[col] for r in rows)}
    allowed_empty = set(EXPECTED_EMPTY_COLUMNS)
    if args.status == "partial":
        # Before the revision stage, lens and donor are empty in every row; fine for a partial upload.
        allowed_empty |= {"lens", "donor_story_key"}
    if empty - allowed_empty:
        raise SystemExit(f"unexpected all-empty columns: {sorted(empty - allowed_empty)}")
    if empty:
        os.environ["HF_ALLOW_EMPTY_COLUMNS"] = "1"  # only the expected ones; checked just above
        print(f"columns empty in every row (expected): {sorted(empty)}")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dataset = Dataset.from_list(rows)
    metadata = {
        "script_name": "scripts/export_run_to_hf.py (pipeline: python -m swf.pipeline)",
        "model": rows[0]["model"],
        "description": "Story-writing feedback: draft, author's note, four editor letters and revisions "
        "(self, matched letter, mismatched letter) for Tell Me A Story continuations. Full prompts and "
        "full responses." + (f" {args.description_note}" if args.description_note else ""),
        "experiment_name": EXPERIMENT,
        "job_id": args.job_id,
        "cluster": args.cluster,
        "artifact_status": args.status,
        "canary": args.canary,
        "code": f"{REPO_URL} @ {commit}",
        "run_config": args.config_file.read_text(encoding="utf-8"),
        "input_datasets": ["google-deepmind/tell_me_a_story (CC-BY 4.0)"],
        "vllm_server_command": args.server_args_file.read_text(encoding="utf-8") if args.server_args_file else None,
    }
    metadata.setdefault("hyperparameters", {})  # the full run config is in run_config
    tags = [EXPERIMENT, "canary" if args.canary else "run"]
    # hf_utility's README says "license: mit"; the prompts contain CC-BY 4.0 stories.
    readme = _generate_readme(dataset, args.dataset, metadata, tags, get_org(), COLUMNS).replace(
        "license: mit", f"license: {LICENSE}", 1
    )
    if f"license: {LICENSE}" not in readme:
        raise SystemExit("could not set the dataset licence in the README")
    repo_id = push_dataset_to_hub(
        dataset=dataset,
        dataset_name=args.dataset,
        metadata=metadata,
        tags=tags,
        column_descriptions=COLUMNS,
        readme=readme,
    )
    back = load_dataset(repo_id, split="train")
    if len(back) != len(rows):
        raise SystemExit(f"read back {len(back)} rows, uploaded {len(rows)}")
    uploaded = {r["request_id"]: r["model_response"] for r in rows}
    mismatched = [r["request_id"] for r in back if uploaded[r["request_id"]] != r["model_response"]]
    if mismatched:
        raise SystemExit(f"{len(mismatched)} responses differ after reading back, e.g. {mismatched[:3]}")
    for extra in args.extra_file:
        url = upload_file_to_repo(args.dataset, str(extra), f"extras/{extra.name}")
        print(f"uploaded {extra} -> {url}")
    print(f"OK: {len(rows)} rows in https://huggingface.co/datasets/{repo_id}, verified by reading back")
    return 0


if __name__ == "__main__":
    sys.exit(main())
