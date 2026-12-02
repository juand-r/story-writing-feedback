"""Permutation tests of the style measures between two conditions (plan: docs/analysis-plan-2026-12-02.md).

Style distance from human (unbiased MMD^2 against the human endings of the same stories) and style variety
(across-story variance relative to the human endings) are one number per condition, so a story-level test is
needed. For two conditions A and B of one author, over the stories scored in both: the statistic is
value(B) - value(A); the null distribution swaps A and B within each story at random (paired permutation).
All four authors: the mean of the per-author statistics, permuting within every author.

Amendments to the plan (2026-12-02, both before the style tests were run):
1. Within one comparison the kernel width is fixed once, by the median heuristic on (up to 1,000) human
   sentences plus (up to 1,000) sentences of each condition, so both conditions use the same kernel.
2. MMD^2 uses all sentences of the texts instead of a random 1,000 per group. A permutation only moves
   whole texts between A and B, so the kernel sums between every pair of texts are computed once and each
   permutation is a weighted sum of them: exact and fast, with no subsampling noise.

Needs outputs/analysis/style_vectors/ from scripts/embed_style.py. Writes
outputs/analysis/2026-12-02/{style_tests.csv, style_results.md}.
Usage (project root): .venv/bin/python scripts/analyze_style.py [--permutations 5000]
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.metrics.style import MMD_MAX_PER_GROUP, median_heuristic_bandwidth, subsample_rows  # noqa: E402

spec = importlib.util.spec_from_file_location("az", Path(__file__).resolve().parent / "analyze_scores.py")
az = importlib.util.module_from_spec(spec)
spec.loader.exec_module(az)

VECTORS = Path("outputs/analysis/style_vectors")
MEASURES = ["style_mmd2_vs_human", "style_variance_rel_human"]
CHUNK_ROWS = 4000


def load(run: str, author: str) -> dict[tuple[str, str], np.ndarray]:
    data = np.load(VECTORS / run / f"{author}.npz")
    return {tuple(k.split("|", 1)): data[k].astype(np.float64) for k in data.files}


def block_sums(texts: list[np.ndarray], sigma: float) -> np.ndarray:
    """M[i, j] = sum of k(x, y) over sentences x of text i and y of text j, k = exp(-d_cos^2 / (2 sigma^2))."""
    lengths = np.array([len(t) for t in texts])
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    unit = np.vstack(texts)
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    owner = np.repeat(np.arange(len(texts)), lengths)
    m = np.zeros((len(texts), len(texts)))
    for lo in range(0, len(unit), CHUNK_ROWS):
        hi = min(lo + CHUNK_ROWS, len(unit))
        d = np.clip(1.0 - unit[lo:hi] @ unit.T, 0.0, 2.0)
        k = np.exp(-(d**2) / (2.0 * sigma**2))
        cols = np.add.reduceat(k, starts, axis=1)  # (rows, texts)
        np.add.at(m, owner[lo:hi], cols)
    return m


def mmd2(m: np.ndarray, lengths: np.ndarray, h: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Unbiased MMD^2 between the human texts (indicator h) and texts x; x may be (permutations, texts)."""
    x = np.atleast_2d(x).astype(float)
    n_h, n_x = lengths @ h, x @ lengths
    term_hh = (h @ m @ h - n_h) / (n_h * (n_h - 1))  # k(x, x) = 1 on the diagonal
    term_xx = (np.einsum("pi,ij,pj->p", x, m, x) - n_x) / (n_x * (n_x - 1))
    term_hx = (x @ (m @ h)) / (n_h * n_x)
    return term_hh + term_xx - 2.0 * term_hx


def variance(centroids: np.ndarray) -> float:
    return float(np.sum(np.var(centroids, axis=0, ddof=1)))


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
            n = len(stories)
            texts = [va[(s, cond_a)] for s in stories] + [vb[(s, cond_b)] for s in stories]
            texts += [va[(s, "human")] for s in stories]
            groups = [np.vstack(texts[i * n : (i + 1) * n]) for i in range(3)]
            pool = np.vstack([subsample_rows(g, MMD_MAX_PER_GROUP, rng) for g in groups])
            sigma = median_heuristic_bandwidth(pool)
            m = block_sums(texts, sigma)
            lengths = np.array([len(t) for t in texts], dtype=float)
            h = np.r_[np.zeros(2 * n), np.ones(n)]
            centroids = np.array([t.mean(axis=0) for t in texts])
            v_h = variance(centroids[2 * n :])
            swap = rng.random((args.permutations, n)) < 0.5
            zeros = np.zeros((args.permutations, n), bool)
            a_ind = np.hstack([~swap, swap, zeros]).astype(float)
            b_ind = np.hstack([swap, ~swap, zeros]).astype(float)
            a0 = np.r_[np.ones(n), np.zeros(2 * n)]
            b0 = np.r_[np.zeros(n), np.ones(n), np.zeros(n)]
            obs_mmd = float(mmd2(m, lengths, h, b0)[0] - mmd2(m, lengths, h, a0)[0])
            obs_var = (variance(centroids[n : 2 * n]) - variance(centroids[:n])) / v_h
            perm_mmd = mmd2(m, lengths, h, b_ind) - mmd2(m, lengths, h, a_ind)
            idx = np.arange(n)
            perm_var = np.array(
                [
                    (variance(centroids[np.where(s, idx, idx + n)]) - variance(centroids[np.where(s, idx + n, idx)]))
                    / v_h
                    for s in swap
                ]
            )
            observed[author] = (obs_mmd, obs_var, n)
            null[author] = np.column_stack([perm_mmd, perm_var])
        for name, members in [(a, [a]) for a in az.AUTHORS] + [("all four", az.AUTHORS)]:
            for j, measure in enumerate(MEASURES):
                obs = float(np.mean([observed[a][j] for a in members]))
                dist = np.mean([null[a][:, j] for a in members], axis=0)
                p = (1 + np.sum(np.abs(dist) >= abs(obs) - 1e-12)) / (1 + len(dist))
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
        idx_q = [i for i, r in enumerate(rows) if r["question"] == question]
        for i, adj in zip(idx_q, az.holm([rows[i]["p"] for i in idx_q]), strict=True):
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
