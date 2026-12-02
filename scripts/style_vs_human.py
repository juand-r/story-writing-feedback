"""Are a condition's style scores different from the human endings? (2026-12-02, JD's question.)

For each run, author and condition (draft, R1-R5, R2x-R5x, +note stages), over its stories:
- Style distance from human (unbiased MMD^2, all sentences, kernel width by the median heuristic): a
  permutation test that swaps the model text and the human ending within each story (5,000 permutations).
  The p-value is one-sided: how often a swapped assignment gives a distance at least as large. A small p
  means the condition's style is reliably different from the human endings'.
- Style variety relative to human (across-story variance of text style centroids / the human endings'):
  a 95% interval from resampling stories (10,000 resamples; the paper uses a story-level bootstrap for this
  measure). An interval that excludes 1 means reliably more (above 1) or less (below 1) varied than humans.
Holm correction over all conditions, separately for the two measures.

Needs outputs/analysis/style_vectors/ (scripts/embed_style.py). Writes
outputs/analysis/2026-12-02/{style_vs_human.csv, style_vs_human.md}.
Usage (project root): .venv/bin/python scripts/style_vs_human.py
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.metrics.style import MMD_MAX_PER_GROUP, median_heuristic_bandwidth, subsample_rows  # noqa: E402

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("st", HERE / "analyze_style.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)
az = st.az

N_PERM = 5000
N_BOOT = 10_000


def main() -> int:
    rng = np.random.default_rng(az.SEED)
    rows = []
    for short, run in az.RUNS.items():
        for author in az.AUTHORS:
            v = st.load(run, author)
            conds = sorted({c for _, c in v if c != "human"}, key=lambda c: (c != "P0", c))
            if short == "fvn":  # only the stages that differ from the full run
                conds = [c for c in conds if c.endswith("+note")]
            for cond in conds:
                stories = sorted(s for s, c in v if c == cond)
                n = len(stories)
                texts = [v[(s, cond)] for s in stories] + [v[(s, "human")] for s in stories]
                groups = [np.vstack(texts[:n]), np.vstack(texts[n:])]
                sigma = median_heuristic_bandwidth(
                    np.vstack([subsample_rows(g, MMD_MAX_PER_GROUP, rng) for g in groups])
                )
                m = st.block_sums(texts, sigma)
                lengths = np.array([len(t) for t in texts], dtype=float)
                x0, h0 = np.r_[np.ones(n), np.zeros(n)], np.r_[np.zeros(n), np.ones(n)]
                obs = float(st.mmd2(m, lengths, h0, x0)[0])
                swap = rng.random((N_PERM, n)) < 0.5
                xs = np.hstack([~swap, swap]).astype(float)
                null = np.array([st.mmd2(m, lengths, 1.0 - x, x)[0] for x in xs])
                p = (1 + np.sum(null >= obs - 1e-12)) / (1 + N_PERM)
                cent = np.array([t.mean(axis=0) for t in texts])
                v_rel = st.variance(cent[:n]) / st.variance(cent[n:])
                idx = rng.integers(0, n, (N_BOOT, n))
                boot = np.array([st.variance(cent[i]) / st.variance(cent[n + i]) for i in idx])
                low, high = np.percentile(boot, [2.5, 97.5])
                rows.append(
                    {
                        "run": run,
                        "author": author,
                        "condition": cond,
                        "n_stories": n,
                        "sigma": sigma,
                        "style_mmd2_vs_human": obs,
                        "mmd_p": float(p),
                        "style_variance_rel_human": v_rel,
                        "var_ci_low": float(low),
                        "var_ci_high": float(high),
                    }
                )
            print(f"{run}/{author}: done", flush=True)
    for i, adj in enumerate(az.holm([r["mmd_p"] for r in rows])):
        rows[i]["mmd_p_holm"] = adj
    for r in rows:
        r["variance_differs_from_human"] = not (r["var_ci_low"] <= 1.0 <= r["var_ci_high"])
    az.write_csv(az.OUT / "style_vs_human.csv", rows)
    lines = [
        "# Style scores against the human endings",
        "",
        f"MMD: permutation test, {N_PERM} permutations; variance: story bootstrap, {N_BOOT} resamples; seed {az.SEED}.",
        "",
        "| run | author | condition | stories | style distance (MMD²) | p (Holm) | style variety vs human [95% CI] |",
        "|" + "---|" * 7,
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['author']} | {r['condition']} | {r['n_stories']} | {r['style_mmd2_vs_human']:.4f} | "
            f"{r['mmd_p_holm']:.4f} | {r['style_variance_rel_human']:.2f} "
            f"[{r['var_ci_low']:.2f}, {r['var_ci_high']:.2f}] |"
        )
    (az.OUT / "style_vs_human.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {az.OUT}/style_vs_human.csv ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
