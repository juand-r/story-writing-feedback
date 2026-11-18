"""Shared data types for every stage of the pipeline.

Backends receive ChatRequest objects and return ChatResult objects; the
pipeline stores ChatResult records. Change this file only with the lead's
agreement, since every track depends on it.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Story:
    """One human-written story, split into a fixed opening and a held-out ending."""

    key: str  # "<split>/<example_id>", e.g. "test/example_004"; example_id repeats across splits
    writing_prompt: str  # TMAS `inputs` field; kept as metadata, not shown to models by default
    full_text: str  # whitespace-normalized story
    part_one: str  # first prefix_fraction of sentences
    human_part_two: str  # the remaining sentences (matched human continuation)
    prefix_fraction: float
    n_sentences_part_one: int
    n_sentences_total: int


@dataclass(frozen=True)
class ChatRequest:
    """One model call.

    max_tokens=None means: use the model's full output limit. temperature/top_p=None
    means: do not send the parameter, so the provider's default applies (required for
    models that reject them, e.g. Claude Opus 5.5). The same holds for top_k, min_p,
    presence_penalty and repetition_penalty (added 2026-11-18 for Qwen's recommended
    settings); top_k, min_p and repetition_penalty are vLLM extensions, sent in the request body.
    """

    request_id: str  # unique and deterministic, e.g. "<story_key>|<model>|<stage>"
    system: str | None
    user: str
    temperature: float | None
    top_p: float | None
    seed: int | None = None
    max_tokens: int | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None


@dataclass
class ChatResult:
    """Everything needed to audit or reproduce one model call."""

    request_id: str
    model: str  # model id as sent to the API / served by vLLM
    text: str  # final answer text, complete and unmodified
    reasoning: str | None  # thinking/reasoning text if the model produced any, else None
    finish_reason: str  # e.g. "stop", "length"; "length" means the output was cut off
    prompt_tokens: int
    completion_tokens: int
    request: ChatRequest
    backend: str  # "openai_compatible" or "anthropic"
    extra: dict = field(default_factory=dict)  # backend-specific metadata (model revision, server args)
