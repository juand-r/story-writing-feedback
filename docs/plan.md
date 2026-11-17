# Pipeline plan (v1, 2026-11-17)

This is the shared plan for building the pipeline. Design source:
`initial-brainstorm.txt`. Flattening measures: Li et al., arXiv:2605.27878v2.

## What the pipeline does, per story and per model M

1. **Split.** Take a human-written TMAS story. Part One is the first
   `prefix_fraction` of its sentences (default 0.4, not yet final). The rest is
   the matched human continuation.
2. **Generate.** M continues the story with prompt P0, then writes an author's
   note with P1. `n_words` in P0 = word count of the human continuation (as in
   Li et al., Appendix B).
3. **Edit.** M plays four editors. Each editor call is one request built from
   the P2 wrapper + one lens (P2.1 craft, P2.2 creativity, P2.3 hermeneutic,
   P2.4 author's-note) + the matching letter instructions (P2.5, or the
   author's-note variant for P2.4). The editor writes NOTES then LETTER; only
   the LETTER section goes to the author.
4. **Revise.** R1 = self-revision with P3 (draft + author's note, no editor).
   R2–R5 = revision with P4, one per editor letter.
5. **Measure.** Score the draft, R1–R5 and the human continuation with the
   flattening measures (thematic motion, affect, style diversity), plus
   other scores later.

Control (approved by JD 2026-11-17, on by default): a *mismatched letter*.
For each story and editor type, the author also revises with a letter of the
same type, by the same model, about a different story (R2x–R5x). Full design:
`docs/framework.md`.

## Models (approved 2026-11-17)

Claude Opus 5.5 and GPT-5.5 (API); Qwen3.8-27B (Spark); Gemma-4-31B-it (mll);
Llama-3.1-8B-Instruct (Spark and mll); Hemmingway-1 (on hold: not downloaded; added after the other models have run).
The same model writes, edits and revises. A different model judges.

## Rules every part of the code follows

- Prompts are copied **verbatim** from `initial-brainstorm.txt`. No rewording.
- No truncation: request the model's full output length; store full text. A
  response that stops because of the length limit is recorded as a failure.
- Every model call is saved: full prompt, full response, any reasoning text,
  finish reason, token counts, model id and revision, sampling parameters.
- Resumable: results are appended to JSONL; a rerun skips finished records.
- Fail loudly. No silent fallbacks, no bare `except`.
- Never upload to HuggingFace in the same process as vLLM.

## Code layout and owners

```
swf/types.py          shared dataclasses (written by the lead; do not change without asking)
swf/data.py           load TMAS, normalize whitespace, split by sentences     Track A
swf/prompts.py        verbatim prompts and template filling                    Track A
swf/parse.py          extract LETTER section, check quoted passages, word counts Track A
swf/pipeline.py       stage runner, resumable JSONL store                      Track A
swf/backends/         OpenAI-compatible client (vLLM server + OpenAI), Anthropic Track B
scripts/vllm_spark.sh start a vLLM server on Spark (docker)                    Track B
scripts/vllm_mll.sbatch run vLLM + pipeline in one mll job                     Track B
swf/metrics/          thematic.py, affect.py, style.py                          Track C
tests/                one test file per module, mirroring swf/
```

Agents do not commit and do not edit files outside their track. They list
any new dependency (exact version) in their report; the lead adds it.
