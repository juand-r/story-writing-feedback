"""Model backends: turn ChatRequests into ChatResults.

Use `make_backend` to build one from a model id; facts per model are in models.py.

Open questions for the researcher (research parameters; the code exposes each one and
decides none of them):

1. Claude Opus 5.5 thinking effort (`effort`): API default is "medium"; low|medium|high|xhigh|max.
   Thinking cannot be switched off.
2. Claude Opus 5.5 thinking text (`thinking_display`): default "omitted" returns no text;
   "summarized" returns a summary (never the raw chain of thought). Same cost either way.
3. Claude Opus 5.5 rejects temperature/top_p; requests must leave them None.
4. GPT-5.5 reasoning effort (`reasoning_effort`): none|low|medium(default)|high|xhigh.
5. GPT-5.5 temperature/top_p: official docs do not say whether they are accepted. Leave them
   None to use the API defaults.

Decided by JD 2026-11-17 (configs/): open models temperature 1.2, top-p 0.95, thinking OFF;
GPT-5.5 and Opus 5.5 at API defaults with medium effort. See docs/run-settings.md.
6. Qwen3.8-27B and Hemmingway-1 think by default at reasoning_effort "xhigh". Thinking on or off,
   and which effort? Set through extra_body={"chat_template_kwargs": {...}}.
7. Gemma-4-31B-it does not think unless chat_template_kwargs {"enable_thinking": true}. On or off?
8. vLLM applies each model's generation_config.json defaults for parameters the request does not
   send (--generation-config auto): top_k=20 for Qwen3.8/Hemmingway, top_k=64 for Gemma-4. Keep
   them, or start vLLM with --generation-config vllm (neutral: top_k off)? The serving scripts
   require this choice as an argument.
9. --max-model-len per model: it is also the output limit when max_tokens is omitted.
"""

from typing import Any

from swf.backends.anthropic_backend import AnthropicBackend
from swf.backends.base import Backend, BatchGenerationError, RetryPolicy
from swf.backends.models import MODEL_SPECS, ModelSpec, get_spec
from swf.backends.openai_compatible import OpenAICompatibleBackend, ThinkingInTextError

__all__ = [
    "MODEL_SPECS",
    "AnthropicBackend",
    "Backend",
    "BatchGenerationError",
    "ModelSpec",
    "OpenAICompatibleBackend",
    "RetryPolicy",
    "ThinkingInTextError",
    "get_spec",
    "make_backend",
]


def make_backend(model_id: str, **kwargs: Any) -> Backend:
    """Build the backend for a registered model, filling in its output limit.

    Args:
        model_id: A key of MODEL_SPECS.
        **kwargs: Passed to the backend constructor. For vLLM models `base_url` is required
            (e.g. "http://localhost:8000/v1"). Anything given here overrides the spec.

    Returns:
        An AnthropicBackend or OpenAICompatibleBackend.

    Raises:
        KeyError: If the model is not registered.
        ValueError: If a required argument for that backend is missing.
    """
    spec = get_spec(model_id)
    if spec.backend == "anthropic":
        kwargs.setdefault("max_output_tokens", spec.max_output_tokens)
        return AnthropicBackend(model=model_id, **kwargs)
    if spec.backend == "openai":
        kwargs.setdefault("max_output_tokens", spec.max_output_tokens)
        return OpenAICompatibleBackend(model=model_id, **kwargs)
    if spec.backend == "vllm":
        if "base_url" not in kwargs:
            raise ValueError(f"{model_id}: pass base_url of the vLLM server")
        kwargs.setdefault("max_output_tokens", None)
        kwargs.setdefault("api_key_env", None)
        return OpenAICompatibleBackend(model=model_id, **kwargs)
    raise ValueError(f"{model_id}: unknown backend kind {spec.backend!r}")
