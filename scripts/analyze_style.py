"""Permutation tests of the style measures between two conditions (plan: docs/analysis-plan-2026-12-02.md).

Style distance from human (MMD^2 against the human endings of the same stories) and style variety (across-
story variance relative to the human endings) are one number per condition, so a story-level test is needed.
For two conditions A and B of one author, over the stories scored in both: the statistic is
value(B) - value(A); the null distribution swaps A and B within each story at random (paired permutation).
All four authors: the mean of the per-author statistics, permuting within every author.

Amendment to the plan (2026-12-02, before running): within one comparison the MMD kernel width is fixed
once, by the median heuristic on the human sentences plus both conditions' sentences, instead of being
re-estimated in every permutation (re-estimating costs about a day). Both conditions are therefore
measured with the same kernel. MMD uses up to 1,000 sentences per group, as measure_run.py does.

Needs outputs/analysis/style_vectors/ from scripts/embed_style.py. Writes
outputs/analysis/2026-12-02/{style_tests.csv, style_results.md}.
Usage (project root): .venv/bin/python scripts/analyze_style.py [--permutations 5000]
"""

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.metrics.style import (  # noqa: E402
    MMD_MAX_PER_GROUP,
    across_story_variance,
    median_heuristic_bandwidth,
    mmd2_unbiased,
    subsample_rows,
)

spec = importlib.util.spec_from_file_location("az", Path(__file__).resolve().parent / "analyze_scores.py")
az = importlib.util.module_from_spec(spec)
spec.loader.exec_module(az)

VECTORS = Path("outputs/analysis/style_vectors")
MEASURES = ["style_mmd2_vs_human", "style_variance_rel_human"]


def load(run: str, author: str) -> dict[tuple[str, str], np.ndarray]:
    data = np.load(VECTORS / run / f"{author}.npz")
    return {tuple(k.split("|", 1)): data[k].astype(np.float64) for k in data.files}


def statistics(a_texts, b_texts, human_texts, sigma, rng) -> tuple[float, float]:
    """(MMD(B) - MMD(A), relative variance(B) - relative variance(A)) for one assignment of texts."""
    human = subsample_rows(np.vstack(human_texts), MMD_MAX_PER_GROUP, rng)
    mmd_a = mmd2_unbiased(human, subsample_rows(np.vstack(a_texts), MMD_MAX_PER_GROUP, rng), sigma=sigma).mmd2
    mmd_b = mmd2_unbiased(human, subsample_rows(np.vstack(b_texts), MMD_MAX_PER_GROUP, rng), sigma=sigma).mmd2
    v_h = across_story_variance(human_texts)
    return mmd_b - mmd_a, (across_story_variance(b_texts) - across_story_variance(a_texts)) / v_h


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=None, help="only the first N comparisons (timing test)")
    args = parser.parse_args()
    rng = np.random.default_rng(az.SEED)
    vectors = {short: {a: load(run, a) for a in az.AUTHORS} for short, run in az.RUNS.items()}
    rows = []
    for question, label, run_a, cond_a, run_b, cond_b in az.comparisons()[: args.limit]:
        observed, null = {}, {}
        for author in az.AUTHORS:
            va, vb = vectors[run_a][author], vectors[run_b][author]
            stories = sorted({s for s, c in va if c == cond_a} & {s for s, c in vb if c == cond_b})
            a_texts = [va[(s, cond_a)] for s in stories]
            b_texts = [vb[(s, cond_b)] for s in stories]
            human_texts = [va[(s, "human")] for s in stories]
            pool = np.vstack(
                [subsample_rows(np.vstack(t), MMD_MAX_PER_GROUP, rng) for t in (human_texts, a_texts, b_texts)]
            )
            sigma = median_heuristic_bandwidth(pool)
            observed[author] = statistics(a_texts, b_texts, human_texts, sigma, rng)
            perms = np.empty((args.permutations, 2))
            for i in range(args.permutations):
                swap = rng.random(len(stories)) < 0.5
                pa = [b if s else a for a, b, s in zip(a_texts, b_texts, swap, strict=True)]
                pb = [a if s else b for a, b, s in zip(a_texts, b_texts, swap, strict=True)]
                perms[i] = statistics(pa, pb, human_texts, sigma, rng)
            null[author] = perms
            observed[author] = (*observed[author], len(stories))
        groups = [(a, [a]) for a in az.AUTHORS] + [("all four", az.AUTHORS)]
        for name, members in groups:
            for j, measure in enumerate(MEASURES):
                obs = float(np.mean([observed[a][j] for a in members]))
                dist = np.mean([null[a][:, j] for a in members], axis=0)
                p = (1 + np.sum(np.abs(dist) >= abs(obs))) / (1 + len(dist))
                rows.append(
                    {
                        "question": question,
                        "comparison": label,
                        "measure": measure,
                        "author": name,
                        "n_stories": int(sum(observed[a][2] for a in members)),
                        "diff": obs,
                        "p": float(p),
                    }
                )
        print(f"{question} {label}: done", flush=True)
    for question in sorted({r["question"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["question"] == question]
        for i, adj in zip(idx, az.holm([rows[i]["p"] for i in idx]), strict=True):
            rows[i]["p_holm"] = adj
            rows[i]["significant"] = adj < 0.05
    out = az.OUT
    out.mkdir(parents=True, exist_ok=True)
    az.write_csv(out / "style_tests.csv", rows)
    lines = ["# Permutation tests of the style measures", "", f"{args.permutations} permutations, seed {az.SEED}.", ""]
    lines += ["| Q | comparison | measure | author | stories | diff (B - A) | p | p Holm |", "|" + "---|" * 8]
    for r in rows:
        mark = " **sig**" if r["significant"] else ""
        lines.append(
            f"| {r['question']} | {r['comparison']} | {r['measure']} | {r['author']} | {r['n_stories']} | "
            f"{r['diff']:.5f} | {r['p']:.4f} | {r['p_holm']:.4f}{mark} |"
        )
    (out / "style_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}/style_tests.csv ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
