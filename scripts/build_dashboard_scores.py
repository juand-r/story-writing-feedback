"""Put the flattening scores on the review dashboard (JD 2026-11-19).

Reads the scoring step's output, outputs/<run>/measures/<author>/per_text.csv (one row per text) and
per_condition.csv (one row per condition: the set-level style measures), and writes
dashboard/site/data/scores/<run>.json plus dashboard/site/data/scores/meta.json (what each measure
means, and which length correction was applied). The story pages show each text's scores; the Scores
tab draws tables and figures from the same files.

Length correction: not decided yet (docs/metrics-decisions.md, item 8), so the default is "none" and
the scores are shown exactly as measure_run.py wrote them. When a correction is decided, implement it in
apply_length_correction below (or in measure_run.py, then rerun it) and rerun this script and the deploy.

Usage (project root, after scripts/build_dashboard_data.py, which clears dashboard/site/data):
    .venv/bin/python scripts/build_dashboard_scores.py --runs full-validation full-validation-note
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard" / "site" / "data" / "scores"
LENGTH_CORRECTIONS = ("none",)

# Per-text measures (one number per text) and set-level ones (one number per condition and author).
# Descriptions follow docs/framework.md section 5 and swf/metrics; "human" is the reference set.
PER_TEXT = {
    "thematic_cv": (
        "Thematic motion",
        "How uneven the jumps in meaning between consecutive sentences are: the coefficient of variation of "
        "the distances between consecutive sentence embeddings (text-embedding-3-large). Low = the story "
        "moves in even, regular steps.",
    ),
    "affective_charge": (
        "Affective charge",
        "Share of sentences whose top emotion label falls in the surprise/curiosity or the conflict family "
        "(GoEmotions classifier; the public checkpoint, not the paper's literary-adapted one, so absolute "
        "values differ from the paper's).",
    ),
    "share_surprise_curiosity": ("Surprise/curiosity share", "Share of sentences in the surprise/curiosity family."),
    "share_conflict": ("Conflict share", "Share of sentences in the conflict family."),
    "share_neutral": ("Neutral share", "Share of sentences whose top emotion label is neutral."),
    "n_words": ("Length (words)", "Number of words in the text (shown because length may need correcting)."),
    "n_sentences": ("Length (sentences)", "Number of sentences in the text."),
}
SET_LEVEL = {
    "style_mmd2_vs_human": (
        "Style distance from human",
        "Unbiased MMD² between the sentence-style embeddings (StyleDistance) of all texts in this condition "
        "and of the 52 human endings. 0 = indistinguishable from the human set. One number per condition.",
    ),
    "style_variance_rel_human": (
        "Style variety vs human",
        "How varied the writing style is across the 52 stories: total variance of the per-story style "
        "centroids divided by the human endings' value. 1 = as varied as the human endings; below 1 = "
        "more uniform. One number per condition.",
    ),
}


def apply_length_correction(rows: list[dict], method: str) -> list[dict]:
    """Return the per-text rows with the chosen length correction applied.

    Only "none" exists: the correction is not decided (docs/metrics-decisions.md item 8). Add the
    chosen method here, and its name to LENGTH_CORRECTIONS, when it is.
    """
    if method == "none":
        return rows
    raise NotImplementedError(f"length correction {method!r} is not implemented; only {LENGTH_CORRECTIONS}")


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def number(value: str) -> float | None:
    return float(value) if value not in ("", "nan", None) else None


def author_scores(measures_dir: Path, method: str) -> dict:
    per_text: dict[str, dict[str, dict[str, float | None]]] = {}
    for row in apply_length_correction(read_csv(measures_dir / "per_text.csv"), method):
        per_text.setdefault(row["story_key"], {})[row["condition"]] = {m: number(row[m]) for m in PER_TEXT}
    set_level = {
        row["condition"]: {m: number(row[m]) for m in SET_LEVEL} | {"n_stories": int(row["n_stories"])}
        for row in read_csv(measures_dir / "per_condition.csv")
    }
    return {"per_text": per_text, "set_level": set_level}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--length-correction", default="none", choices=LENGTH_CORRECTIONS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = []
    for run in args.runs:
        measures = ROOT / "outputs" / run / "measures"
        if not measures.is_dir():
            print(f"{run}: no measures directory, skipped")
            continue
        authors = {}
        for author_dir in sorted(p for p in measures.iterdir() if p.is_dir()):
            if not (author_dir / "per_text.csv").exists():
                raise FileNotFoundError(f"{author_dir}/per_text.csv missing: rerun scripts/measure_run.py")
            authors[author_dir.name] = author_scores(author_dir, args.length_correction)
            n = sum(len(c) for c in authors[author_dir.name]["per_text"].values())
            print(f"{run}/{author_dir.name}: {n} scored texts")
        (OUT / f"{run}.json").write_text(json.dumps(authors, ensure_ascii=False))
        runs.append(run)
    meta = {
        "runs": runs,
        "length_correction": args.length_correction,
        "per_text": {k: {"label": v[0], "description": v[1]} for k, v in PER_TEXT.items()},
        "set_level": {k: {"label": v[0], "description": v[1]} for k, v in SET_LEVEL.items()},
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"wrote {OUT} (length correction: {args.length_correction})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
