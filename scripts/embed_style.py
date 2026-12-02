"""Save the StyleDistance sentence vectors of every scored text, for testing the style measures (2026-12-02).

measure_run.py computes style distance and style variety per condition but does not keep the vectors, so
those set-level measures cannot be given p-values. This script embeds the same texts the same way
(swf.scoring_texts, swf.metrics.style.make_styledistance_embedder) and writes one file per author and run:
outputs/analysis/style_vectors/<run>/<author>.npz, key "<story>|<condition>" -> (sentences x 768) float32.
Texts identical across runs (the +note run reuses P0, R1, R5, R5x) are embedded once.

Usage (project root): .venv/bin/python scripts/embed_style.py --runs full-validation full-validation-note
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.metrics.style import make_styledistance_embedder  # noqa: E402
from swf.pipeline import load_config  # noqa: E402
from swf.scoring_texts import sentences_of, texts_to_score  # noqa: E402

AUTHORS = ["qwen3.8-27b", "gemma-4-31b", "opus-5.5", "llama-3.1-8b"]
OUT = Path("outputs/analysis/style_vectors")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=None, help="embed only this many texts per author (timing test)")
    args = parser.parse_args()
    embed = make_styledistance_embedder()
    cache: dict[str, np.ndarray] = {}  # text hash -> vectors, shared across runs
    for run in args.runs:
        for author in AUTHORS:
            target = OUT / run / f"{author}.npz"
            if target.exists() and args.limit is None:
                print(f"{target} exists, skipped")
                continue
            config = load_config(Path("configs") / run / f"{author}.toml")
            records = [json.loads(line) for line in open(config.store_path, encoding="utf-8") if line.strip()]
            texts = texts_to_score(records, config)
            items = sorted(texts.items())[: args.limit]
            start, vectors = time.time(), {}
            for (story, condition), text in items:
                h = hashlib.sha256(text.encode()).hexdigest()
                if h not in cache:
                    cache[h] = np.asarray(embed(sentences_of(text)), dtype=np.float32)
                vectors[f"{story}|{condition}"] = cache[h]
            print(f"{run}/{author}: {len(vectors)} texts in {time.time() - start:.0f} s", flush=True)
            if args.limit is None:
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, **vectors)
    return 0


if __name__ == "__main__":
    sys.exit(main())
