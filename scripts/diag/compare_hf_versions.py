"""Print what Qwen3.8-27B looks like to vLLM under the current Python environment.

Run once in each environment (transformers 5.5.4 and 5.8.0) and diff the two outputs. Covers
everything transformers can influence when vLLM serves the model: the parsed model config (vLLM's
get_config), the tokenizer, and the chat-template prompt for real canary requests (thinking off).
CPU only. Usage: <env>/bin/python scripts/diag/compare_hf_versions.py --prompts ... --out x.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

SNAPSHOT = (  # noqa: E501
    "/datastor2/jdr/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
)


def sha(values) -> str:
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm.transformers_utils.config import get_config

    config = get_config(SNAPSHOT, trust_remote_code=False)
    text_config = config.get_text_config()
    tokenizer = AutoTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    rows = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line]
    prompts = {}
    for row in rows:
        messages = ([{"role": "system", "content": row["system"]}] if row.get("system") is not None else []) + [
            {"role": "user", "content": row["user"]}
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(row["original_text"], add_special_tokens=False)["input_ids"]
        prompts[row["request_id"]] = {
            "prompt_sha": sha(ids),
            "n_prompt_tokens": len(ids),
            "answer_sha": sha(answer_ids),
            "prompt_tail": text[-120:],
        }
    report = {
        "versions": {"transformers": transformers.__version__, "vllm": vllm.__version__},
        "config_class": type(config).__name__,
        "text_config_class": type(text_config).__name__,
        "text_config": json.loads(json.dumps(text_config.to_dict(), default=str, sort_keys=True)),
        "tokenizer_class": type(tokenizer).__name__,
        "vocab_size": len(tokenizer),
        "special_tokens": tokenizer.special_tokens_map,
        "chat_template_sha": sha(tokenizer.chat_template),
        "prompts": prompts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True, ensure_ascii=False))
    print(f"wrote {args.out}: transformers {transformers.__version__}, {len(prompts)} prompts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
