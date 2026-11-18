"""Send ONE real draft request (P0) for one story and check the answer, before a full run.

Catches, for the cost of one call: a server that is down or serves another model, settings
that do not reach the model, thinking text from a model that should not think, an answer
that lands in the reasoning field instead of the text, and a cut-off answer.

Usage (project root):
    .venv/bin/python scripts/smoke_backend.py --config configs/canary/qwen3.8-27b.toml [--base-url URL]
    .venv/bin/python scripts/smoke_backend.py --config configs/canary-v2/gpt-5.5.toml --role editor --base-url URL

--role editor tests the config's fixed [editor] model instead of the author (--base-url then
overrides the editor's address).

Prints the settings sent and the first 600 characters of the answer. Exit code 1 on any problem.
"""

import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from swf.data import load_tmas  # noqa: E402
from swf.parse import word_count  # noqa: E402
from swf.pipeline import FINISH_OK, load_config, make_backend, make_editor_backend  # noqa: E402
from swf.prompts import continuation_prompt  # noqa: E402
from swf.types import ChatRequest  # noqa: E402

SMOKE_STORY = "test/example_004"
THINK_MARKERS = ("<think>", "</think>", "<|channel>", "<channel|>", "<start_of_thinking>")
PREVIEW_CHARS = 600


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-url", help="vLLM server address, overriding the config")
    parser.add_argument("--role", choices=("author", "editor"), default="author")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.role == "editor":
        if config.editor is None:
            parser.error("--role editor, but the config has no [editor]")
        editor = config.editor
        if args.base_url:
            editor = dataclasses.replace(editor, backend_args={**editor.backend_args, "base_url": args.base_url})
        config = dataclasses.replace(config, editor=editor)
        model, sampling, backend_args = editor.model, editor.sampling, editor.backend_args
        build = make_editor_backend
    else:
        if args.base_url:
            config = dataclasses.replace(config, backend_args={**config.backend_args, "base_url": args.base_url})
        model, sampling, backend_args = config.model, config.sampling, config.backend_args
        build = make_backend
    story = next(s for s in load_tmas() if s.key == SMOKE_STORY)
    prompt = continuation_prompt(story.part_one, word_count(story.human_part_two))
    request = ChatRequest(
        request_id=f"{SMOKE_STORY}|{model}|SMOKE-{args.role}",
        system=prompt.system,
        user=prompt.user,
        temperature=sampling.temperature,
        top_p=sampling.top_p,
        seed=sampling.seed,
        max_tokens=sampling.max_tokens,
        top_k=sampling.top_k,
        min_p=sampling.min_p,
        presence_penalty=sampling.presence_penalty,
        repetition_penalty=sampling.repetition_penalty,
    )
    [result] = build(config).generate([request])

    problems = []
    if result.finish_reason != FINISH_OK:
        problems.append(f"finish_reason {result.finish_reason!r}")
    if not result.text.strip():
        problems.append("empty answer text (the answer may have gone to the reasoning field)")
    is_open = "base_url" in backend_args
    if is_open and (result.reasoning or any(m in result.text for m in THINK_MARKERS)):
        problems.append("thinking text from an open model that should not think")

    print(f"role: {args.role}; model reported: {result.model}")
    print(f"sent: {result.extra.get('sent_params')}")
    print(f"server max_model_len: {result.extra.get('server_max_model_len')}")
    print(f"finish: {result.finish_reason}; tokens in/out: {result.prompt_tokens}/{result.completion_tokens}")
    print(f"answer: {word_count(result.text)} words (target {word_count(story.human_part_two)})")
    print(f"reasoning: {len(result.reasoning or '')} characters")
    print("--- answer begins ---")
    print(result.text[:PREVIEW_CHARS])
    print("--- end of preview ---")
    if problems:
        print("SMOKE TEST FAILED: " + "; ".join(problems))
        return 1
    print("SMOKE TEST OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
