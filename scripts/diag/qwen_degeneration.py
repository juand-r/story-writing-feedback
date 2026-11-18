"""Diagnose Qwen3.8-27B's word salad (canary v2): a server fault, or the sampling settings?

Two subcommands, both run against a live vLLM server (inside scripts/vllm_mll_pair.sbatch):

score     Feed each stored answer back to the server with its original prompt and record, for
          every answer token, the probability the model gives it (vLLM `prompt_logprobs`, raw
          model probabilities before temperature) and its rank. If a healthy model ranks the
          first word of a garbage answer far outside the tokens top-p 0.95 could pick, sampling
          at temperature 1.2 cannot have produced it.
generate  Re-run every prompt N times with given sampling settings and concurrency, and record
          whether each answer is word salad (swf.checks.min_function_word_share < 0.15).
          Options added 2026-11-18: --model and --chat-template-kwargs (other models, e.g. Llama),
          --kinds / --request-ids (which prompts), --logprobs N (record every generated token's id,
          probability and the model's top-N alternatives) and --show-special-tokens (keep hidden
          control tokens in the text and return token ids), for the first-token probe.

Outputs are append-only JSONL; a rerun skips (prompt, condition, sample) rows already written.
Answers are capped at --max-tokens (default 4096): this is a diagnosis, not experiment data,
and every original salad began within the first ~1,700 tokens.

Usage (inside a job; $SWF_EDITOR_BASE_URL is set by the sbatch script):
    python scripts/diag/qwen_degeneration.py score --prompts configs/diag/qwen-degeneration-prompts.jsonl \
        --out outputs/diag-qwen-degeneration/score-default.jsonl
    python scripts/diag/qwen_degeneration.py generate --prompts ... --condition t1.2-c8 \
        --temperature 1.2 --top-p 0.95 --samples 10 --concurrency 8 --out outputs/diag-qwen-degeneration/gen.jsonl
"""

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2 as httpx  # pinned in both environments (requirements.txt)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swf.checks import DEGENERATE_FUNCTION_WORD_SHARE, min_function_word_share  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B"
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}  # as in the canary (JD: thinking off)
SEED_BASE = 20261117
TOP_LOGPROBS = 20
TIMEOUT_S = 3600.0


def server_root(base_url: str) -> str:
    """'http://host:port/v1' -> 'http://host:port' (/tokenize is not under /v1)."""
    return base_url.rstrip("/").removesuffix("/v1")


def messages_of(row: dict) -> list[dict]:
    messages = []
    if row.get("system") is not None:
        messages.append({"role": "system", "content": row["system"]})
    messages.append({"role": "user", "content": row["user"]})
    return messages


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def done_keys(path: Path, fields: tuple[str, ...]) -> set[tuple]:
    if not path.exists():
        return set()
    return {
        tuple(json.loads(line)[f] for f in fields) for line in path.read_text(encoding="utf-8").splitlines() if line
    }


class Appender:
    """Thread-safe append of one JSON line per result, flushed at once."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, row: dict) -> None:
        with self._lock:
            self._handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._handle.flush()


# ---------------------------------------------------------------------------------------- score
def score_one(client: httpx.Client, root: str, row: dict) -> dict:
    """Probability and rank of every token of the stored answer, given the original prompt."""
    tok = client.post(
        f"{root}/tokenize",
        json={
            "model": MODEL,
            "messages": messages_of(row),
            "add_generation_prompt": True,
            "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        },
    )
    tok.raise_for_status()
    prompt_ids = tok.json()["tokens"]
    ans = client.post(
        f"{root}/tokenize", json={"model": MODEL, "prompt": row["original_text"], "add_special_tokens": False}
    )
    ans.raise_for_status()
    answer_ids = ans.json()["tokens"]
    resp = client.post(
        f"{root}/v1/completions",
        json={
            "model": MODEL,
            "prompt": prompt_ids + answer_ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": TOP_LOGPROBS,
        },
    )
    resp.raise_for_status()
    plp = resp.json()["choices"][0]["prompt_logprobs"]
    if len(plp) != len(prompt_ids) + len(answer_ids):
        raise RuntimeError(
            f"{row['request_id']}: {len(plp)} prompt_logprobs for {len(prompt_ids) + len(answer_ids)} tokens"
        )
    tokens = []
    for pos, token_id in enumerate(answer_ids, start=len(prompt_ids)):
        entry = plp[pos]
        if entry is None or str(token_id) not in entry:
            raise RuntimeError(f"{row['request_id']}: no logprob for token {token_id} at position {pos}")
        chosen = entry[str(token_id)]
        top = sorted(entry.values(), key=lambda e: e["rank"])
        tokens.append(
            {
                "token": chosen["decoded_token"],
                "logprob": chosen["logprob"],
                "rank": chosen["rank"],
                "top1": top[0]["decoded_token"],
                "top1_logprob": top[0]["logprob"],
                # Probability mass (temperature 1) of the tokens the model ranks above this one,
                # counted from the top-20 list; exact when rank <= 20, a lower bound otherwise.
                "mass_above": sum(math.exp(e["logprob"]) for e in top if e["rank"] < chosen["rank"]),
            }
        )
    return {"prompt_tokens": len(prompt_ids), "answer_tokens": len(answer_ids), "tokens": tokens}


def cmd_score(args: argparse.Namespace) -> int:
    rows = load_rows(args.prompts)
    done = done_keys(args.out, ("request_id",))
    out = Appender(args.out)
    root = server_root(args.base_url)
    with httpx.Client(timeout=TIMEOUT_S) as client:
        for row in rows:
            if (row["request_id"],) in done:
                continue
            scored = score_one(client, root, row)
            ranks = [t["rank"] for t in scored["tokens"]]
            first = scored["tokens"][0]
            out.write({"request_id": row["request_id"], "kind": row["kind"], "label": args.label, **scored})
            print(
                f"{row['kind']:10} {row['request_id'][:70]:70} first={first['token']!r} "
                f"p={math.exp(first['logprob']):.2e} "
                f"rank={first['rank']} top1={first['top1']!r} | share of tokens ranked >20: "
                f"{sum(r > TOP_LOGPROBS for r in ranks) / len(ranks):.3f}",
                flush=True,
            )
    return 0


# ------------------------------------------------------------------------------------- generate
def sample_seed(request_id: str, condition: str, sample: int) -> int:
    digest = hashlib.sha256(f"{SEED_BASE}|{request_id}|{condition}|{sample}".encode()).hexdigest()
    return int(digest[:8], 16)


def token_id(token: str) -> int:
    """'token_id:123' (vLLM return_tokens_as_token_ids) -> 123."""
    prefix = "token_id:"
    if not token.startswith(prefix):
        raise ValueError(f"expected {prefix}<id>, got {token!r}")
    return int(token[len(prefix) :])


def token_records(logprobs: dict) -> list[dict]:
    """Every generated token: id, probability (raw model probability, before temperature/top-p),
    whether it is among the model's top-N, its rank there, and the top-N alternatives."""
    records = []
    for entry in logprobs["content"]:
        top = [[token_id(t["token"]), round(t["logprob"], 4)] for t in entry["top_logprobs"]]
        chosen = token_id(entry["token"])
        ranks = [i for i, (tid, _) in enumerate(top, start=1) if tid == chosen]
        records.append(
            {
                "id": chosen,
                "logprob": round(entry["logprob"], 4),
                "rank_in_top": ranks[0] if ranks else None,
                "top": top,
            }
        )
    return records


def cmd_generate(args: argparse.Namespace) -> int:
    kinds = set(args.kinds.split(","))
    rows = [r for r in load_rows(args.prompts) if r["kind"] in kinds]
    if args.request_ids:
        wanted = args.request_ids.split(",")
        rows = [r for r in rows if r["request_id"] in wanted]
        if len(rows) != len(wanted):
            raise SystemExit(f"found {len(rows)} of {len(wanted)} requested prompts")
    if not rows:
        raise SystemExit("no prompts selected")
    done = done_keys(args.out, ("request_id", "condition", "sample"))
    jobs = [(row, i) for row in rows for i in range(args.samples) if (row["request_id"], args.condition, i) not in done]
    out = Appender(args.out)
    sampling = {"temperature": args.temperature, "top_p": args.top_p}
    extra = {}
    template_kwargs = json.loads(args.chat_template_kwargs)
    if template_kwargs:
        extra["chat_template_kwargs"] = template_kwargs
    if args.logprobs:
        extra.update(logprobs=True, top_logprobs=args.logprobs)
    if args.show_special_tokens:
        extra.update(skip_special_tokens=False, return_tokens_as_token_ids=True)
    if args.top_k is not None:
        extra["top_k"] = args.top_k
    if args.presence_penalty is not None:
        sampling["presence_penalty"] = args.presence_penalty
    print(
        f"condition={args.condition} {sampling} extra={extra} concurrency={args.concurrency} "
        f"jobs={len(jobs)} (skipped {len(rows) * args.samples - len(jobs)} done)",
        flush=True,
    )
    client = httpx.Client(timeout=TIMEOUT_S, limits=httpx.Limits(max_connections=args.concurrency + 2))

    def one(job: tuple[dict, int]) -> None:
        row, i = job
        body = {
            "model": args.model,
            "messages": messages_of(row),
            "max_tokens": args.max_tokens,
            "seed": sample_seed(row["request_id"], args.condition, i),
            **sampling,
            **extra,
        }
        started = time.time()
        resp = client.post(f"{args.base_url.rstrip('/')}/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        text = choice["message"]["content"] or ""
        share = min_function_word_share(text)
        out.write(
            {
                "request_id": row["request_id"],
                "kind": row["kind"],
                "input_has_salad": row["input_has_salad"],
                "condition": args.condition,
                "sample": i,
                "seed": body["seed"],
                "sent": {k: v for k, v in body.items() if k != "messages"},
                "text": text,
                "reasoning": choice["message"].get("reasoning") or choice["message"].get("reasoning_content"),
                "finish_reason": choice["finish_reason"],
                "completion_tokens": data["usage"]["completion_tokens"],
                "min_function_word_share": round(share, 4),
                "salad": share < DEGENERATE_FUNCTION_WORD_SHARE,
                "seconds": round(time.time() - started, 1),
                "tokens": token_records(choice["logprobs"]) if args.logprobs else None,
            }
        )
        print(
            f"{args.condition} {row['request_id'][:60]:60} #{i} salad={share < DEGENERATE_FUNCTION_WORD_SHARE} "
            f"share={share:.2f} tokens={data['usage']['completion_tokens']}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for future in [pool.submit(one, job) for job in jobs]:
            future.result()  # re-raise the first error
    client.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("score", "generate"):
        p = sub.add_parser(name)
        p.add_argument("--prompts", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--base-url", default=os.environ.get("SWF_EDITOR_BASE_URL"))
    sub.choices["score"].add_argument("--label", required=True, help="which server, e.g. default / tf58")
    g = sub.choices["generate"]
    g.add_argument("--condition", required=True)
    g.add_argument("--temperature", type=float, required=True)
    g.add_argument("--top-p", type=float, required=True)
    g.add_argument("--top-k", type=int)
    g.add_argument("--presence-penalty", type=float)
    g.add_argument("--samples", type=int, required=True)
    g.add_argument("--concurrency", type=int, required=True)
    g.add_argument("--max-tokens", type=int, default=4096)
    g.add_argument("--model", default=MODEL)
    g.add_argument(
        "--chat-template-kwargs",
        default=json.dumps(CHAT_TEMPLATE_KWARGS),
        help="JSON; '{}' sends none (models without a thinking switch, e.g. Llama)",
    )
    g.add_argument("--kinds", default="degenerate", help="comma-separated prompt kinds to run")
    g.add_argument("--request-ids", help="comma-separated request ids (default: all of the chosen kinds)")
    g.add_argument("--logprobs", type=int, default=0, help="record every token with the model's top-N (max 20)")
    g.add_argument("--show-special-tokens", action="store_true")
    args = parser.parse_args()
    if not args.base_url:
        raise SystemExit("--base-url not given and SWF_EDITOR_BASE_URL not set")
    return cmd_score(args) if args.command == "score" else cmd_generate(args)


if __name__ == "__main__":
    sys.exit(main())
