"""Tokenize the diagnosis prompts and stored answers with Qwen3.8's tokenizer under the CURRENT
transformers version; write token ids and the tokenizer's pre-tokenizer/decoder settings.

Used 2026-11-18 to compare transformers 5.5.4 (mll .venv-mll) with 5.8.0 (.venv-mll-tf58) on
Spark, in two scratch venvs holding only transformers==<v>, tokenizers==0.22.2,
huggingface_hub==1.33.0, Jinja2==3.1.6, sentencepiece==0.2.3 (the mll versions), with the
tokenizer files copied from the mll snapshot (md5 checked):
    <venv>/bin/python scripts/diag/tokenizer_dump_ids.py <tokenizer-files-dir> \
        configs/diag/qwen-degeneration-prompts.jsonl ids-<version>.json
Then compare the two JSON files (scripts/diag/tokenizer_compare.py).
"""

import json
import sys

import transformers
from transformers import AutoTokenizer

files, prompts, out = sys.argv[1], sys.argv[2], sys.argv[3]
tok = AutoTokenizer.from_pretrained(files)
res = {"cls": type(tok).__name__, "v": transformers.__version__, "rows": []}
for line in open(prompts):
    r = json.loads(line)
    ids = tok(r["original_text"], add_special_tokens=False)["input_ids"]
    msgs = ([{"role": "system", "content": r["system"]}] if r.get("system") else []) + [
        {"role": "user", "content": r["user"]}
    ]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pids = tok(p, add_special_tokens=False)["input_ids"]
    res["rows"].append(
        {
            "id": r["request_id"],
            "answer_ids": ids,
            "prompt_ids": pids,
            "roundtrip_ok": tok.decode(ids) == r["original_text"],
        }
    )
# backend details
bt = tok.backend_tokenizer if hasattr(tok, "backend_tokenizer") else None
res["normalizer"] = str(bt.normalizer) if bt else None
res["pre_tokenizer"] = str(bt.pre_tokenizer)[:600] if bt else None
res["decoder"] = str(bt.decoder)[:300] if bt else None
json.dump(res, open(out, "w"))
print(res["cls"], res["v"], "roundtrip ok:", sum(x["roundtrip_ok"] for x in res["rows"]), "/", len(res["rows"]))
