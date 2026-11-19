# Run settings (decided by JD 2026-11-17)

Config files: `configs/canary/*.toml` (one per model). Model revisions:
`docs/models.lock`. Append changes with a date; do not rewrite.

## Sampling and thinking

| Model | Runs on | Temperature | Top-p | Thinking | Effort |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | Spark (vLLM) | 1.2 | 0.95 | none (no thinking mode) | — |
| Qwen3.8-27B | Spark (vLLM) | 1.2 | 0.95 | **OFF** (`enable_thinking = false`) | — |
| Gemma-4-31B-it | mll (vLLM) | 1.2 | 0.95 | **OFF** (`enable_thinking = false`) | — |
| GPT-5.5 (`gpt-5.5-2026-04-23`) | OpenAI API | API default (not sent) | API default (not sent) | API default (on) | `reasoning_effort = "medium"` |
| Claude Opus 5.5 (`claude-opus-5-5`) | Anthropic API | API default (the API rejects any value) | API default | always on (cannot be switched off) | `effort = "medium"` |

**Changed 2026-11-18 for Qwen3.8-27B (JD): Qwen's recommended thinking-off settings — see
"Decision 2026-11-18" at the end of this file. Changed 2026-11-18 for Llama-3.1-8B (JD): Meta's
recommended temperature 0.6, top-p 0.9 — see "Decision 2026-11-18 — Llama". The table above is
the original decision.**

The same settings apply to every stage (draft, author's note, editors,
revisions). Temperature 1.2 and top-p 0.95 are the values Li et al. used for
their OLMo continuations (Appendix B).

Choices I made to carry these settings out (not separate research decisions):

- **vLLM servers start with `--generation-config vllm`**, so only the temperature
  and top-p above apply. With the default (`auto`), vLLM would also apply each
  model's own `generation_config.json` (e.g. top_k = 20 for Qwen3.8, top_k = 64 for
  Gemma-4), which would change the sampling JD did not ask for.
- **Seeds** (open models): base seed 20261117; each request gets its own seed derived
  from the base seed and its request id (`swf.pipeline.request_seed`), so runs are
  reproducible but different requests do not share random numbers. (Changed the same
  day after red-team review 2: one shared seed would have given every condition the
  same random draws.) The APIs get no seed (Anthropic has none; OpenAI's is not
  guaranteed).
- **Opus 5.5 thinking text**: API default ("omitted"), so no thinking text is
  returned. "summarized" would return a summary at the same cost; not used.
- **Output length**: no `max_tokens` is sent to vLLM, so each model may use the
  rest of its context window (`--max-model-len 32768`, far above the longest
  expected output). The APIs are sent their full limit (128,000 tokens). Any
  answer cut off by the limit is recorded as a failure.
- **Reasoning parser**: Qwen3.8 uses `qwen3` and Gemma-4 uses `gemma4`, even
  with thinking off, so any thinking that leaks out is separated and recorded
  rather than mixed into the story. The canary checks that open-model results
  carry no thinking text.

## Known limitations before the full run (from red-team review 3, 2026-11-17)

- A request that fails with an error that is not retried (e.g. an API 400) stops its whole
  stage, and nothing is stored for it, so a rerun hits it again. Fine for the canary; for
  the full run, record such errors as failed records instead.
- At most 8 requests run at once by default (`max_concurrency` in `[backend.args]`);
  measure throughput in the canary before sizing the full run.

## 2026-11-17 — open models moved to mll for the canary (JD)

The Spark GPU is unavailable: the running kernel (6.17.0-1029-nvidia) has no NVIDIA driver
module (only 6.17.0-1014 has one; package `linux-modules-nvidia-580-open-6.17.0-1029-nvidia`
not installed). JD will fix the driver later. Until then Llama-3.1-8B and Qwen3.8-27B run on
mll like Gemma-4, in `.venv-mll` (vLLM 0.19.1), with the same settings: `--max-model-len 32768`,
`--generation-config vllm`, temperature 1.2, top-p 0.95, thinking off. Tensor parallel: Llama 1
A40, Qwen 2, Gemma 4. Scripts: `scripts/canary/submit_mll.sh`, `mll_job.sh`, `harvest_mll.sh`;
Qwen's weights are downloaded to mll with `scripts/download_model_mll.sbatch` at the pinned
revision. Note: the Spark container has a different vLLM (0.17.1); if the full run uses both
machines for the same model, results would mix two vLLM versions.

## 2026-11-17 — GPT-5.5 draft length: accepted, corrected in analysis (JD)

In the canary, GPT-5.5 wrote drafts 1.53–2.26x the requested length (five stories; Opus 5.5:
1.02–1.07x). Tried on test/example_004 (target 560 words), one sample each: a sentence adapted
from P3/P4 ("approximately N words (no more than 10% longer or shorter)") gave 1,003 words; an
explicit range with a hard maximum gave 979; reasoning effort "none" gave 1,255 (1,030 with the
sentence); "high" gave 959 (987 with the sentence). No prompt or effort setting brought it near
the target. **Decision (JD): keep GPT's prompt identical to the other models' and correct for
length in the analysis** (Li et al., Appendix G; `swf/metrics/length.py`). The trial code was
removed; GPT keeps reasoning effort "medium".

## 2026-11-17 — fixed editor: Qwen3.8-27B (JD)

Every editor letter is written by Qwen3.8-27B (revision 37561816), whatever the author model,
with temperature 1.2, top-p 0.95, thinking off, per-request seeds from base seed 20261117,
`--max-model-len 32768`, `--generation-config vllm`, reasoning parser `qwen3`. Config: the
`[editor]` section of `configs/canary-v2/*.toml`. Editor requests carry `|editor=<model>` in
their id and `role: editor` in the record.

How the runs are split (Qwen runs on mll; API keys stay on Spark):
- Open authors (Llama, Gemma): one mll job (`scripts/vllm_mll_pair.sbatch`) with the author's
  vLLM server and a Qwen editor server on separate GPUs (Llama 1 + Qwen 2 A40s; Gemma 4 + 2).
- Qwen as author: one mll job, one Qwen server for both roles.
- API authors (GPT-5.5, Opus 5.5): drafts and notes on Spark (`--phases draft`), letters in an
  mll job (`--phases edit`, editor server only), revisions on Spark (`--phases revise`). The
  canary-v1 drafts and notes are reused where the requests are identical (the pipeline refuses
  a stored request that differs from the one it builds).

## 2026-11-18 — Qwen3.8-27B word salad: diagnosis before any settings change (JD)

**What happened.** In canary v2, 16 Qwen-written answers turned into word salad (function-word
share below 0.15 in some 200-word window): 9 of 80 letters and 7 of 53 Qwen-author texts. 3 of
the 7 author texts had salad in their input already (revisions of the degenerate draft for
story 010). One letter (craft letter for GPT-5.5's story 030) is garbage from its first token
and never recovers (7,070 tokens of mixed scripts and code); every other letter starts "NOTES".

**What we checked (no fault found yet).** Requests carry only temperature 1.2, top-p 0.95, a
seed and `enable_thinking: false`. Server: bf16 weights, no quantization, KV cache bf16, prefix
caching off, no speculative decoding (MTP), FlashAttention 2 for the 16 full-attention layers,
Triton/FLA kernel for the 48 Gated DeltaNet (linear-attention) layers, CUDA graphs on, tensor
parallel 2 on A40 (sm_86). Logs: no errors, no preemptions, at most 8 requests at once; one
"format mismatch" warning that vLLM calls a false positive (PR #38255).

**Deviations from the makers' advice.** Qwen's model card recommends, for thinking-off mode,
temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 (thinking mode: 1.0 / 0.95 / 20 / 0);
we use 1.2 / 0.95 / no top-k / 0. The vLLM recipe asks for transformers >= 5.8.0; our mll
environment has 5.5.4 (vLLM 0.19.1 reads Qwen's config with its own class, so transformers mainly
affects the tokenizer and chat template).

**Diagnosis (JD approved 2026-11-18), `scripts/diag/`:** the 16 failed prompts plus 3 normal
letters (`configs/diag/qwen-degeneration-prompts.jsonl`, built by `build_degeneration_prompts.py`).
1. Score: the model's probability and rank for every token of each stored answer (vLLM
   `prompt_logprobs`, raw probabilities). A first token far outside the top-p 0.95 set means the
   server, not the temperature, produced the garbage.
2. Re-run each failed prompt at 1.2: 10 samples with 8 requests at once (as in the canary),
   5 samples one at a time, 10 samples with `--enforce-eager`, 10 samples in a second
   environment with transformers 5.8.0 (`.venv-mll-tf58`).
3. Re-run at Qwen's recommended thinking-off settings, with and without presence penalty 1.5.
4. CPU check: do the two environments give the same config, tokenizer and prompt tokens?
Answers are capped at 4,096 tokens (diagnosis only; every original salad began by ~1,700 tokens).
Outputs: `outputs/diag-qwen-degeneration/`. No experiment setting changes until JD decides.

**Result 2026-11-18 — transformers 5.5.4 vs 5.8.0 (job 127727 + `scripts/diag/tokenizer_*.py`).**
The parsed model config is identical. The tokenizer is not: 5.5.4 loads Qwen's own
`tokenizer.json` as is (class `TokenizersBackend`); 5.8.0 builds `Qwen2Tokenizer` and replaces the
file's pre-tokenizer rule (`[\p{L}\p{M}]+` becomes `\p{L}+`), so the two split text differently
only around Unicode combining marks (Thai, Telugu, Devanagari vowel signs, ...). All 19 diagnosis
prompts tokenize identically; 12 of 19 stored answers (the ones containing word salad) do not.
TMAS contains no combining marks, and in the canary-v2 stores they occur only in prompts that
already contain earlier word salad. So the transformers version cannot have started the word salad.
(Which split matches Qwen's training is not established; 5.5.4 follows the shipped file.)
Follow-up the same day (Spark, `scripts/diag/tokenizer_*.py`): the newest release, transformers
5.23.0 (with huggingface_hub 2.4.0, tokenizers 0.23.3), has a dedicated `Qwen3_5Tokenizer` that
uses the shipped file's rule, so it tokenizes all 19 prompts AND all 19 answers exactly like
5.5.4. Only 5.8.0 differs (it applies the older Qwen2 rule). The 5.8.0 environment already has
huggingface_hub 1.33.0, the newest that transformers 5.8.0 accepts (it requires < 2.0).

## Decision 2026-11-18 — Qwen3.8-27B uses Qwen's recommended thinking-off settings (JD)

JD, after the diagnosis above: "use the recommended settings for qwen". From now on, Qwen3.8-27B
(as editor and as author) runs with the settings Qwen's model card recommends for thinking-off
("Instruct (or non-thinking) mode", README "Best Practices"):

| Setting | Before (2026-11-17) | Now |
|---|---|---|
| temperature | 1.2 | 0.7 |
| top_p | 0.95 | 0.8 |
| top_k | not set (off) | 20 |
| min_p | not set (0) | 0.0 |
| presence_penalty | not set (0) | 1.5 |
| repetition_penalty | not set (1.0) | 1.0 |
| thinking | off | off (unchanged) |

Evidence (re-runs of the 16 prompts that produced word salad in canary v2; counts are answers
whose prompt had no word salad already; full tables: `outputs/diag-qwen-degeneration/summary.md`):

| Settings | Word salad |
|---|---|
| 1.2 / 0.95, 8 requests at once (as in the canary) | 13/130 |
| 1.2 / 0.95, --enforce-eager | 11/130 |
| 1.2 / 0.95, transformers 5.8.0 | 7/130 |
| 0.7 / 0.8 / top-k 20 | 0/130 |
| 0.7 / 0.8 / top-k 20 / presence penalty 1.5 (adopted) | 0/130 |

At the adopted settings every one of the 90 letters had a parseable LETTER section (83/90 at
1.2), and no answer contained Chinese, Cyrillic, Arabic, Thai, Korean or Japanese characters
(Qwen warns a presence penalty can cause language mixing; 18/130 answers at 1.2 had such
characters). Both recommended variants gave 0/130; we adopt the full recommendation including the
presence penalty, as the model card states it.

Consequences:
- Qwen now differs from the other open models' settings; the settings are recorded per role in
  every record (`sent_params`), and the analysis must report them per model.
- Gemma-4-31B-it stays at 1.2 / 0.95 for now (0 word salad in canary v2). Llama-3.1-8B: decision
  still open (held job 127379).
- Still to do before the next run: put these settings in the configs (`top_k` and
  `presence_penalty` are not yet in `SamplingConfig`; they go in the request body), extend the
  checker to verify them, and re-run the canary for the parts Qwen writes.
- Unexplained: two letters began with garbage from the very first token (canary v2: craft letter
  for GPT's story 030; diagnosis: one re-run of the creativity letter for Gemma's story 030, at
  1.2, 8 at once). Not seen at either recommended setting (0 of 320 answers). See the follow-up below if run.

**Final diagnosis numbers (all jobs done 2026-11-18).** One request at a time: 5/65 word salad on
clean prompts (the other rows above are final). Dataset with every re-run answer:
`latkes/story-writing-feedback-diag-qwen-degeneration` (880 rows; extras: scoring, environment
comparison, `summary.md`). Garbage from the first word on a clean prompt: 1 of 455 re-runs at 1.2
(the creativity letter for Gemma's story 030, 8 at once), 0 of 260 at the recommended settings.

## 2026-11-18 — follow-up diagnosis (JD approved)

1. **First-token probe (Qwen).** The two letters that began with garbage (craft letter for GPT's
   story 030; creativity letter for Gemma's story 030) are re-run 100 times each at 1.2 / 0.95,
   8 at once, first 30 tokens only, with vLLM returning every generated token id (hidden control
   tokens included: `skip_special_tokens=false`, `return_tokens_as_token_ids=true`) and its raw
   probability with the top 20 alternatives. A garbage start whose first visible token is preceded
   by a hidden token points to the sampler picking a control token; a visible first token far
   outside the top 20 points to a server fault. `qwen_diag_job.sh probe`.
2. **Llama-3.1-8B settings.** All 5 canary-v1 Llama drafts were word salad at 1.2 / 0.95 (5,400–
   8,500 words against 560–1,246-word targets). The 5 draft prompts (`configs/diag/
   llama-draft-prompts.jsonl`, from `build_llama_prompts.py`) are re-run 20 times each at 1.2 /
   0.95 and at Meta's recommended 0.6 / 0.9 (Llama's `generation_config.json`), capped at 8,192
   tokens; word salad and length against the target are compared. `qwen_diag_job.sh llama`.
   A full-pipeline Llama trial at 0.6 / 0.9 (notes, revisions with Qwen letters) follows with the
   next canary.

## 2026-11-18 — Qwen's recommended settings implemented (JD: "put Qwen's new settings into the pipeline")

- **Code.** `ChatRequest` and `SamplingConfig` gained `top_k`, `min_p`, `presence_penalty` and
  `repetition_penalty` (unset = not sent). The vLLM backend sends `presence_penalty` as a normal
  parameter and `top_k`, `min_p`, `repetition_penalty` in the request body together with the
  configured `extra_body` (setting one in both places is refused). The OpenAI-API and Anthropic
  backends refuse them. Records written before the change still match requests that leave the new
  fields unset, so stored drafts can be reused.
- **Checker.** `check_store` now verifies `presence_penalty` and the merged request body (which holds
  `top_k`, `min_p`, `repetition_penalty`) for every record, per role.
- **Configs: `configs/canary-v3/`.** Every `[editor.sampling]` is Qwen's thinking-off
  recommendation (0.7 / 0.8 / top-k 20 / min-p 0 / presence penalty 1.5 / repetition penalty 1.0);
  so is Qwen's own `[sampling]` as author. Gemma stays at 1.2 / 0.95; GPT-5.5 and Opus 5.5 at API
  defaults. **Llama is a trial at Meta's 0.6 / 0.9, not an adopted setting** (JD asked to experiment).
- **Canary v3** (`scripts/canary-v3/`, copies of the v2 scripts with paths changed so the held v2
  Llama job's scripts stay untouched): same 5 stories. GPT-5.5, Opus 5.5 and Gemma reuse their
  canary-v2 drafts, notes and self-revisions R1 (identical requests: the editor is not involved);
  all letters, all letter-based revisions, and everything Qwen and Llama write are new.

**Result 2026-11-18 — first-token probe (job 127873, `scripts/diag/analyze_probe.py`,
`outputs/diag-qwen-degeneration/probe-summary.md`, uploaded to the diagnosis dataset's extras/).**
200 runs (100 per prompt) at 1.2 / 0.95, 8 at once: **0 garbage starts.** The first token was
always one of the model's top three ("NOTES" 196 times, "##" 3, "#" 1); no hidden control token was
ever generated. Bound from the logged probabilities: at the first position the model's top 20
tokens hold 99.9% of the probability, and still at least 97.9% after temperature 1.2, so top-p
0.95 can only ever pick among those 20. The stored garbage letter's first token ("Pregnancy") is
ranked 171,857th, so **correct sampling cannot have produced it.** Something went wrong inside the
server for that one request (wrong probabilities, or a sampling fault); a hidden token before it is
not excluded, but none appeared in 200 runs. It is rare: 2 garbage starts in about 700 letter
generations at 1.2 (80 in canary v2, 455 diagnosis re-runs, 200 probe runs), 0 in 260 at the
recommended settings. Cause not found. The checker's word-salad test flags such a letter as a hard
failure, so it cannot pass a run silently.

## Decision 2026-11-18 — a word-salad letter is thrown out and written again (JD)

JD: "a letter that turns out to be word salad should be tossed, and another one generated."
Before, such a letter reached the author and the checker failed the run afterwards.

- **Test:** the same word-salad test as the checker (`swf/degeneration.py`: some 200-word stretch
  with under 15% function words), applied to the editor's whole answer, before parsing.
- **What happens:** the answer is stored as failed (reason "degenerate letter (word salad)") and the
  editor writes the letter again under a new request id, `...|attempt=2|editor=<model>` (then
  `attempt=3`); each try gets its own seed from its id. At most 3 tries (`MAX_LETTER_ATTEMPTS`).
  The author gets the first try that is not word salad. Discarded tries stay in the store.
- **If all 3 tries are word salad** the letter counts as failed: its revisions are not run and the
  checker reports a hard failure.
- **Older stores:** a letter accepted before this change that is word salad by the test is treated
  the same way when the edit phase runs again (a new try is written; the old record is kept). If
  revisions were already written with it, the pipeline refuses to continue (their prompts would
  differ), so such a store must be redone under a new store path.
- **Split runs** (letters on mll, revisions on Spark): a revision whose letter still needs another
  try waits ("deferred") until an edit phase writes it.
- **Checker:** counts each letter once (not once per try); accepts a discarded try that has a usable
  replacement; and checks that every letter-based revision's prompt contains the usable letter
  (hard failure otherwise). Unparseable letters (no LETTER heading) are unchanged: not rewritten,
  allowed up to 10%.
- **Applies from the next job.** The canary-v3 jobs already running (Gemma 127888, letters for
  GPT/Opus 127886) use the previous code; the new code is copied to mll only after they finish.

**Result 2026-11-18 — Llama-3.1-8B settings (job 127874; `scripts/diag/analyze_llama.py`;
dataset `latkes/story-writing-feedback-diag-llama-settings`, 200 rows).** The 5 canary draft
prompts, 20 runs each:

| Setting | Word salad | Draft words / target: median (range) | Hit the 8,192-token cap |
|---|---|---|---|
| 1.2 / 0.95 (original) | 96/100 | 6.38 (0.22–14.22) | 26/100 |
| Meta's 0.6 / 0.9 | **0/100** | **0.97** (0.65–1.63) | 0/100 |

Canary-v3 Llama trial at 0.6 / 0.9 (job 127889, full pipeline with Qwen letters at the new
settings): 75/75 records ok, 0 word salad, 20/20 letters parse, drafts 0.72–1.02x the target,
revisions all changed from the draft (similarity 0.27–0.92). The trial setting is NOT adopted;
that is JD's decision. (Adopted later the same day: see "Decision 2026-11-18 — Llama".)

**Observation 2026-11-18 — canary v3, Qwen as author at the recommended settings:** its
self-revision (R1) and its revisions with a letter about a different story (R2x–R5x) are mostly
word-for-word copies of the draft (similarity 0.98–1.00; e.g. story 020 R1 and R2x are byte-identical
to the draft), while its revisions with the matched letter change the draft (similarity 0.71–0.90).
At 1.2 (canary v2) its R1 changed the draft (0.68–0.98). The letter-revision prompt allows setting
suggestions aside ("act on the suggestions you find persuasive, and set aside any you do not"), and
Gemma also often leaves its draft unchanged with a mismatched letter (red-team brief item 14
expected this). Not a pipeline fault; recorded for the analysis: for Qwen at these settings, R1 is
effectively "no revision".

## Decision 2026-11-18 — Llama uses Meta's recommended settings (JD)

JD, after the Llama diagnosis: "use the 0.6 / 0.9 setting as the default for llama". From now on
Llama-3.1-8B-Instruct runs with temperature 0.6 and top-p 0.9 (the values in its
`generation_config.json`), no top-k, no penalties, for every stage it writes (drafts, notes,
revisions). Config: `configs/canary-v3/llama-3.1-8b.toml` (values unchanged from the trial; the
comment now says adopted). Evidence: word salad in 96/100 drafts at 1.2 / 0.95 (median 6.4x the
target length) vs 0/100 at 0.6 / 0.9 (median 0.97x); the canary-v3 Llama run at 0.6 / 0.9 passed
every check.

Settings now differ by model: Qwen3.8-27B (editor and author) 0.7 / 0.8 / top-k 20 / presence
penalty 1.5; Llama-3.1-8B 0.6 / 0.9; Gemma-4-31B-it 1.2 / 0.95 (no word salad seen); GPT-5.5 and
Opus 5.5 API defaults. Every record stores what was sent (`sent_params`); the analysis must report
the settings per model. The held canary-v2 Llama job (127379, at 1.2 / 0.95) stays on hold (JD).

## Correction 2026-11-18 — the word-salad test missed salad at the end of a text

Found by the data validator. The test's 200-word windows stepped by 50 words and stopped short of
the end (up to 49 final words were never examined), and salad confined to the last sentence or
two was averaged away. Fixed in `swf/degeneration.py`: the last window now ends at the last word,
and any 50-word window under 11% function words also counts (0 of 1,040 known-good texts fall
under 14%). The pipeline (letter rewriting) and the checker use the new test. Numbers above were
measured with the old test; recomputed (all diagnosis summaries and both diagnosis datasets were
regenerated and re-uploaded):

| Result | Old test | New test |
|---|---|---|
| Qwen at 1.2, 8 at once (clean prompts) | 13/130 | 16/130 |
| Qwen at 1.2, one at a time | 5/65 | 6/65 |
| Qwen at 1.2, --enforce-eager | 11/130 | 14/130 |
| Qwen at 1.2, transformers 5.8.0 | 7/130 | 10/130 |
| Qwen at recommended settings (both variants) | 0/130 | 0/130 (unchanged) |
| Llama drafts at 1.2 | 96/100 | 97/100 (the validator judged 2 more as breaking down in their last sentence) |
| Llama drafts at 0.6 / 0.9 | 0/100 | 0/100 (unchanged) |
| Canary v2: Qwen's letters | 9/80 | 11/80 |
| Canary v3: every text, every author | 0 | 0 (unchanged) |

Both decisions (Qwen at its recommended settings, Llama at 0.6 / 0.9) rest on the unchanged rows.

## Findings 2026-11-18 — canary v3 data validation (for the analysis; no settings changed)

- **Llama revisions often open with a remark or label** ("Here is the revised Part Two,
  incorporating the editor's suggestions:"): 19 of 45; its drafts do not. The prompts forbid it.
  The checker now lists such openings (`opens_with_remark`). Left in, they would distort the
  measures; how to handle them (strip the first line before measuring, or not) is open.
- **Llama ignores the revision length limit** (±10% of the draft): 38 of 45 revisions are outside
  it (0.74–1.68x). Qwen's matched revisions also run long (12 of 20 over +10%, up to 1.28x).
- **Copying with a mismatched letter:** Qwen 20/20 R2x–R5x at similarity >= 0.983 (13 identical);
  Gemma 17/20 at >= 0.95 (5 identical). Qwen's R1: 5/5 >= 0.976.
- Settings, letter routing, donors, quotations and truncation all passed (validator report).
Note: the copying finding is written up in full, with definitions, in `docs/observations.md`
(2026-11-18). "Identical" counts for Gemma depend on the definition: 3/20 mismatched revisions are
identical text, 5/20 the same words ignoring spacing, 7/20 similarity >= 0.999.

## Decision 2026-11-18 — revision prompts: "make real revisions" (JD)

Reason: Qwen and Gemma returned the draft unchanged with a mismatched letter, and Qwen also in its
self-revision (`docs/observations.md`). JD's decision:
- **Self-revision (R1, P3):** add "Make real revisions; do not return the draft unchanged."
- **Letter revision (R2–R5 and R2x–R5x, P4, one shared text):** keep "act on the suggestions you find
  persuasive, and set aside any you do not", and add "Make real revisions; do not return the draft
  unchanged. If you *really* think your draft needs no revisions, please say so briefly and why,
  rather than writing the draft." (JD's wording; final period added.)
- Changing the prompt only for the mismatched letter was rejected: the two letter conditions must
  differ only in the letter.

Implementation (`swf/prompts.py`): the verbatim brainstorm texts P3 and P4 are unchanged; the pipeline
sends `P3_SELF_REVISION_SENT` and `P4_EDITOR_LETTER_REVISION_SENT`, which insert the sentences right
after "Write only the revised Part Two, as it would appear on the page." A revision answer shorter
than 30% of the draft is marked `checks.declined` (`swf.parse.is_declined_revision`): the checker
lists it, and `scripts/measure_run.py` leaves it out of the flattening measures.

Consequence: revisions written before this change (canary v1–v3) used the old prompts. The next
test run (canary v4) reuses drafts, notes and letters from canary v3 and writes every revision again.
Also fixed today after the red-team review: 50-word salad windows now move one word at a time with
a 0.09 cutoff (Qwen at 1.2, 8 at once: 15/130, not 16/130; all other rows of the correction table
unchanged).

**Result 2026-11-18 — canary v4** (jobs 128031–128033 on mll, GPT-5.5 and Opus 5.5 on Spark;
datasets `latkes/story-writing-feedback-canary-v4-*`): all five authors 75/75 ok, 0 hard failures,
0 word salad, 0 declined revisions. The new revision sentences did not reduce copying by Qwen or
Gemma (`docs/observations.md`, result 2026-11-18). GPT-5.5 and Opus 5.5 changed their drafts more
than in v3. Llama: 24/45 revisions open with a remark or label.

**Findings 2026-11-18 — canary v4 data validation (soft checks widened; no settings changed).**
The validator confirmed prompts (all 225 revision prompts rebuilt byte for byte), reused rows,
letter routing, settings and copy counts, and found commentary the checker missed. The checker now
also lists (soft): remark openings with more patterns (incl. markdown labels such as
"**Revised Part Two**" and notes like "(A note before the revision: the editor's letter seems to be
written for a different manuscript ...)"), remarks in the last two paragraphs ("In this revised
version, I've ...", "I made the following changes:" + bullets), and revisions that repeat whole
paragraphs (2+ near-repeats). Canary v4 counts: Llama 29/45 remark openings, 5 closing remarks,
1 paragraph loop (story 010 R1); Opus 1 opening note (story 004 R4x, a mismatched letter); GPT,
Qwen, Gemma none. Closing remarks were absent in v3 (0 by this check): the new revision sentence may
invite comments on the letter (untested). Length: GPT-5.5 revisions average 1.46x the draft
(45/45 outside ±10%; v3 1.42x), Llama 32/45, Qwen 11/45, Gemma 7/45, Opus 3/45 outside.

## 2026-11-18 — reminder test (JD agreed): the request repeated at the end of the prompt

Qwen and Gemma kept copying the draft after the "make real revisions" sentences (canary v4). In the
revision prompts the instructions come first and 1,500–3,000 words of story, draft and note/letter
follow. Test: repeat the request as the last thing in the prompt, right before the model writes.
- Self-revision ends with: "Now write your revised Part Two. Make real revisions; do not return the
  draft unchanged." Letter revisions end with the same plus "If you *really* think your draft needs
  no revisions, please say so briefly and why, rather than writing the draft." (`swf.prompts`
  `END_REMINDER_SELF`, `END_REMINDER_LETTER`; config key `revision_reminder_at_end = true`, off by default.)
- Qwen and Gemma only, the 5 canary stories, revisions only (drafts, notes, letters reused from canary
  v4): `configs/diag-reminder/`, `scripts/canary-v4/submit_mll.sh <qwen|gemma> diag-reminder`.
- Outcome decides: copying drops -> the instruction's position was the cause; JD then decides whether
  to adopt it for all five authors (every author's revisions re-run). Copying stays -> these models
  deliberately keep the draft; report copy rates with every comparison.

## 2026-11-18 — thinking options, checked against official documentation (JD asked)

| Model | Thinking option? | Our setting | Source |
|---|---|---|---|
| Qwen3.8-27B | Yes, **on by default**; off per request with `enable_thinking: false` | off | model card (README of the pinned snapshot): "Thinking mode is on by default and can be disabled per request" |
| Gemma-4-31B-it | Yes ("configurable thinking modes"), **off unless enabled** (`<\|think\|>` token at the start of the system prompt, or `enable_thinking=True`) | off (`enable_thinking: false` sent explicitly) | huggingface.co/google/gemma-4-31B-it (current card; our snapshot 518276fb has no README) |
| Llama-3.1-8B-Instruct | **No** thinking mode (none mentioned) | n/a | huggingface.co/meta-llama/Llama-3.1-8B-Instruct |
| GPT-5.5 | Reasoning model; `reasoning.effort` = none, low, **medium (default)**, high, xhigh | medium | developers.openai.com/api/docs/models/gpt-5.5 (does not say what "none" does) |
| Claude Opus 5.5 | **Always on, cannot be turned off** (`thinking: disabled` returns 400); depth via `effort`, default **medium** | medium | Anthropic API reference (claude-api skill, cached 2026-11-03) |
**Result (reminder test):** small effect only (`docs/observations.md`, result 2026-11-18 — reminder
test): Qwen's mismatched-letter near-copies 20/20 -> 17/20 (one is a decline note), Gemma's 17/20 ->
13/20; Qwen's self-revisions still near-copies (5/5). Not adopted; JD to decide.

## Decision 2026-11-18 — the reminder is adopted for all authors (JD)

JD: "repeat the request at the end of the prompt, this is best. We have spent enough time
iterating, so this is probably fine after this change." From the next run on, every author's
revision prompts end with `END_REMINDER_SELF` (self-revision) or `END_REMINDER_LETTER` (letter
revisions), i.e. config key `revision_reminder_at_end = true` in every config. The code default stays
false so that older configs (canary v1–v4) still rebuild their stored requests exactly.
Iteration on the revision prompts ends here; next is scaling up the number of stories.

## 2026-11-18 — full run on the 52 validation stories (JD)

JD: "go with the validation stories. Run everything except for GPT model, I can add funds for that
later." Configs: `configs/full-validation/` (all 52 TMAS validation stories; adopted settings; the
end-of-prompt reminder on; GPT-5.5's config is ready but not run). Scripts: `scripts/run/`, copies of
the canary-v3 scripts that take the run name from `RUN` (`RUN=full-validation`); jobs get 8 hours
and are resumable (the store is append-only and the pipeline now saves every 32 requests). Plan:
- mll: Qwen (author = editor, 2 A40s), Gemma + Qwen editor (6), Llama + Qwen editor (3).
- Opus 5.5: drafts and notes on Spark (`run_api.sh opus draft`), letters on mll
  (`API_AUTHORS=opus-5.5 submit_mll.sh edit-api`), revisions on Spark (`run_api.sh opus revise <job>`).
- Partial results are uploaded to `latkes/story-writing-feedback-full-validation-<model>` while jobs
  run (`harvest_mll.sh` with the default `STATUS=partial`), and `STATUS=final` at the end.
Dry run with the test backend: 780 records per author (52 x 15), no problems, every revision prompt
ends with the reminder.

## Decision 2026-11-18 — author remarks are removed before measuring, in a separate step (JD)

JD: strip author comments that are not part of the story, "but this should be a separate process,
the original response from the author should be preserved, and also we need to be SURE that this
removal piece is actually working correctly (i.e., you should validate it by hand)."
- `swf/clean.py` (`clean_story`) removes whole paragraphs of remarks at the very start or end of a
  draft or revision (labels such as "Revised Part Two:", sentences such as "Here's the revised Part
  Two, incorporating the editor's suggestions:", first-person remarks about the editor's letter,
  closing remarks such as "I made the following changes:" with their bullet lists, and a closing
  moral "The story of X is one of ..."). It never removes everything and never touches the middle.
- The result stores are never edited. `scripts/strip_remarks.py` writes the cleaned texts and
  exactly what was removed to `outputs/<run>/clean/<model>.jsonl`, plus `<model>_review.md`.
  `scripts/measure_run.py` measures the cleaned text.
- **Validated by hand (2026-11-18):** all 51 removals in canary v3, canary v4 and the reminder test
  were read in full (removed text, where the story now starts and ends). The first version was wrong
  in 4 of 51: a missed closing block (v3 Llama 004 R2x), two Qwen notes where only the first of
  several remark paragraphs went (reminder test 004 R5x, 020 R4x), and a closing moral left in (v4
  Llama 010 R1). After the fixes all 51 are right and nothing else changed. A run over all 460
  human-written texts (every Part One and Part Two) removed nothing after one more fix (a human
  Part Two opens "Of course, that's where I found myself", which the first rule would have cut).
  `tests/test_clean.py` pins these cases. The full run's removals will be read the same way.

## 2026-11-18 23:14 CST — Revisions cut off by the length limit are written again (JD)

Four Llama-3.1-8B revisions in the full run never stopped (about 24,000 words each, until the 32k
context was full; `docs/observations.md`). Asked whether to regenerate them, and whether with a new
seed, JD answered "yes on both". The pipeline now writes a cut-off revision again as attempt 2 (then 3,
the same number of tries as for word-salad letters), with the same prompt and a new seed derived from
the new request id (`...|attempt=2`). The cut-off try stays in the store with status `truncated`.
The checker accepts a cut-off try when a later try of the same revision is ok, the readable export and
the review website show the usable try, and the website flags the revision as rewritten. Tests:
`tests/test_revision_retry.py`. Applied by rerunning the Llama full-run job; only the 4 retries are
sent.

## 2026-11-18 23:46 CST — Condition "+note": every editor sees the author's note (JD)

JD asked (2026-11-18) to also run the condition where the craft, creativity and meaning editors see the
author's note, not only the author's-aims editor (the design option in `docs/data-decisions.md`,
2026-11-17; the full run had it off). Run name **full-validation-note**, authors Qwen3.8-27B, Gemma-4-31B,
Llama-3.1-8B and Opus 5.5 (not GPT-5.5).

- **Configs:** `configs/full-validation-note/`, identical to `configs/full-validation/` except
  `editors_see_author_note = true` and their own stores.
- **Shared texts:** `scripts/seed_note_store.py` copied P0, P1, R1, E_author_note, R5 and R5x (every
  try) from the full run into the new stores (312 records each; Llama 315 with its 3 cut-off R5x tries).
  These stages do not depend on the three editors, keep their request ids, prompts and seeds, and are
  reused, so both conditions are compared on the same drafts. `scripts/dry_run.py` confirms that a run
  sends exactly 468 requests per author (E_craft/creativity/hermeneutic+note and R2–R4(+x)+note, 52 each).
- **Prompt:** the three editors get the opening of P2.4 ("The author of Part Two has sent this note with
  the draft:" and the note) before their own, unchanged, instructions. A red-team review found the +note
  prompt identical to the no-note prompt apart from that block (PASS; its fixes: copy-rate grouping of
  +note stages, and dataset descriptions that say which rows are copied).
- **Jobs:** `RUN=full-validation-note scripts/run/submit_mll.sh qwen|gemma|llama` (uploads the seeded
  store), `RUN=full-validation-note API_AUTHORS=opus-5.5 scripts/run/submit_mll.sh edit-api`, then after
  that job completes `RUN=full-validation-note scripts/run/run_api.sh opus revise <job>` (with
  `scripts/with_api_keys.py`). Harvest as for the full run, with RUN=full-validation-note.

## 2026-11-19 04:06 CST — Full run and "+note" run: finished

Both runs are complete for Qwen3.8-27B, Gemma-4-31B, Llama-3.1-8B and Opus 5.5 (GPT-5.5 not run). Eight
HF datasets, every one read back after upload: `latkes/story-writing-feedback-full-validation-<model>`
and `latkes/story-writing-feedback-full-validation-note-<model>` (list in the experiment's
HUGGINGFACE_REPOS.md). Rows: 780 each; Llama 784 (full run) and 785 (+note), because revisions that ran
past the length limit are kept as `truncated` next to their `|attempt=2` retry (4 in the full run,
rewritten after JD's go-ahead; 2 in the +note run, rewritten automatically by the new pipeline rule).
Scores (`outputs/<run>/measures/`) were computed after the last remark-removal fix. Remark removal was
read by hand for every author in both runs (`docs/observations.md`). Comparison scripts:
`scripts/compare_copy_rates.py --craft-creativity-meaning-only outputs/full-validation
outputs/full-validation-note` and `scripts/note_letter_stats.py outputs/full-validation
outputs/full-validation-note`. The length correction for the flattening scores (docs/metrics-decisions.md
item 8) is still to be decided before those scores are compared.
