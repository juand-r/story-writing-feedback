"""Facts about each target model that the backends need, with the source of each fact.

Only facts go here (output limits, which parameters an API rejects, how thinking is
switched). Research choices (thinking on or off, reasoning effort, sampling values)
are NOT decided here; they are arguments of the backends; the open questions are listed in
swf/backends/__init__.py.

For models served by vLLM, `max_output_tokens` is None: an omitted max_tokens makes
vLLM allow max_model_len - prompt_length tokens (vllm/entrypoints/utils.py
get_max_tokens, read in vLLM 0.17.1 in the Spark container and in vLLM 0.19.0 on mll),
so the server's --max-model-len sets the limit.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """What the backends must know about one model.

    Attributes:
        model_id: Exact id sent to the API / served by vLLM.
        backend: "anthropic", "openai" or "vllm".
        max_output_tokens: Full output limit to request when ChatRequest.max_tokens is None.
            None for vLLM models (the server fills in max_model_len - prompt_length).
        accepts_sampling_params: Whether temperature/top_p may be sent. None = not
            documented; the caller must choose explicitly.
        source: Where the facts above were read.
        notes: Constraints a user of this model must know.
    """

    model_id: str
    backend: str
    max_output_tokens: int | None
    accepts_sampling_params: bool | None
    source: str
    notes: str = ""


CLAUDE_OPUS_5_5 = ModelSpec(
    model_id="claude-opus-5-5",
    backend="anthropic",
    max_output_tokens=128_000,
    accepts_sampling_params=False,
    source=(
        "claude-api skill (cached 2026-11-03): SKILL.md 'Current Models' and shared/models.md table "
        "'Claude Opus 5.5 | claude-opus-5-5 | 1M | 128K'; sampling removed: SKILL.md thinking table "
        "row 'Claude Opus 5.5 ... Sampling: Removed - 400' and api-version 2026-10-21 (the default "
        "of anthropic SDK 2.10.0) rejects temperature/top_p/top_k on every model."
    ),
    notes=(
        "Thinking is always on (thinking={type:'disabled'} returns 400); effort low|medium|high|xhigh|max, "
        "API default 'medium'. Thinking text is 'omitted' (empty) by default; display='summarized' returns "
        "a summary, never the raw chain of thought. No seed parameter. A safety decline is "
        "stop_reason='refusal'. 128K output needs streaming. Batch API allows 300K output with beta "
        "'output-300k-2026-03-24' (shared/model-migration.md, Opus 5.5 feature set); not used here."
    ),
)

GPT_5_5 = ModelSpec(
    model_id="gpt-5.5-2026-04-23",
    backend="openai",
    max_output_tokens=128_000,
    accepts_sampling_params=None,
    source=(
        "https://developers.openai.com/api/docs/models/gpt-5.5 (read 2026-11-17): 'gpt-5.5', snapshot "
        "'gpt-5.5-2026-04-23', '1,050,000 context window', '128,000 max output tokens', reasoning.effort "
        "none|low|medium(default)|high|xhigh. Both ids are listed by GET /v1/models (checked 2026-11-17)."
    ),
    notes=(
        "Official docs read here do not say whether temperature/top_p are accepted (older GPT-5.x accept "
        "them only with reasoning effort 'none', per third-party sources only). Chat Completions does not "
        "return reasoning text; only the reasoning token count (usage.completion_tokens_details)."
    ),
)

QWEN3_8_27B = ModelSpec(
    model_id="Qwen/Qwen3.8-27B",
    backend="vllm",
    max_output_tokens=None,
    accepts_sampling_params=True,
    source="HF model card README.md and chat_template.jinja at revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0.",
    notes=(
        "Thinks by default (template: enable_thinking undefined -> thinking, reasoning_effort default "
        "'xhigh'; also 'medium', 'low'). Switch with extra_body chat_template_kwargs "
        "{'enable_thinking': false} or {'reasoning_effort': ...}. Needs --reasoning-parser qwen3. "
        "generation_config.json sets top_k=20, which vLLM applies by default (--generation-config auto)."
    ),
)

HEMMINGWAY_1 = ModelSpec(
    model_id="HemmingwayAI/Hemmingway-1",
    backend="vllm",
    max_output_tokens=None,
    accepts_sampling_params=True,
    source=(
        "HF API https://huggingface.co/api/models/HemmingwayAI/Hemmingway-1 (sha faba5746..., read 2026-11-17); "
        "'Altworld/Hemmingway-1' answers HTTP 307 and redirects here."
    ),
    notes=(
        "Fine-tune of Qwen3.8-27B; same chat template (thinks by default, reasoning_effort xhigh). "
        "Architecture Qwen3_5ForCausalLM, which is NOT in the model registry of vLLM 0.17.1 (Spark) or "
        "0.19.0 (mll): it may not load in either. generation_config top_k=20."
    ),
)

GEMMA_4_31B_IT = ModelSpec(
    model_id="google/gemma-4-31B-it",
    backend="vllm",
    max_output_tokens=None,
    accepts_sampling_params=True,
    source=(
        "config.json, generation_config.json, chat_template.jinja of snapshot "
        "518276fb130dc81caf9a4f772e65e63ef2526493 on mll (refs/main there)."
    ),
    notes=(
        "Thinking is OFF unless chat_template_kwargs {'enable_thinking': true}; vLLM 0.19 has a 'gemma4' "
        "reasoning parser. 62.5 GB in bf16. generation_config top_k=64. The mll copy's revision "
        "(518276fb) is not the current HF main (842da379)."
    ),
)

LLAMA_3_1_8B_INSTRUCT = ModelSpec(
    model_id="meta-llama/Llama-3.1-8B-Instruct",
    backend="vllm",
    max_output_tokens=None,
    accepts_sampling_params=True,
    source="HF API (sha 0e9e39f249a16976918f6564b8830bc894c89659, same snapshot on Spark and mll).",
    notes="No thinking mode. generation_config sets temperature 0.6, top_p 0.9 (overridden by our request values).",
)

MODEL_SPECS: dict[str, ModelSpec] = {
    s.model_id: s for s in (CLAUDE_OPUS_5_5, GPT_5_5, QWEN3_8_27B, HEMMINGWAY_1, GEMMA_4_31B_IT, LLAMA_3_1_8B_INSTRUCT)
}


def get_spec(model_id: str) -> ModelSpec:
    """Look up a model's spec.

    Raises:
        KeyError: If the model is not registered (add it here, with its source, first).
    """
    if model_id not in MODEL_SPECS:
        raise KeyError(f"no ModelSpec for {model_id!r}; known: {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[model_id]
