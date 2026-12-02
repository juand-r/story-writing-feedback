"""Paired tests of the per-text flattening scores (plan: docs/analysis-plan-2026-12-02.md).

For each question (Q0-Q4), author and primary measure (thematic motion, affective charge): the mean paired
difference (condition B minus condition A, over stories scored in both), a 95% bootstrap interval, a
two-sided Wilcoxon signed-rank test, the standardized effect d_z, and the difference as a share of the
draft-to-human gap. Holm correction within each question. Also a Friedman test across R2-R5 (Q3), and
two sensitivity analyses: scores residualized on log(sentences), and near-copies of the draft dropped.

Writes outputs/analysis/2026-12-02/{tests.csv, friedman.csv, results.md}.
Usage (project root): .venv/bin/python scripts/analyze_scores.py
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swf.checks import similarity  # noqa: E402

RUNS = {"fv": "full-validation", "fvn": "full-validation-note"}
AUTHORS = ["qwen3.8-27b", "gemma-4-31b", "opus-5.5", "llama-3.1-8b"]
MEASURES = ["thematic_cv", "affective_charge"]
LENGTH = ["n_sentences", "n_words"]
SEED = 20261202
N_BOOT = 10_000
NEAR_COPY = 0.95
MEANINGFUL_GAP_SHARE = 0.25  # proposed in the plan; JD to accept or change
OUT = Path("outputs/analysis/2026-12-02")
NOTE = "+note"


def comparisons() -> list[tuple[str, str, str, str, str, str]]:
    """(question, label, run A, condition A, run B, condition B); difference = B - A."""
    out = [("Q0", "R1 vs draft", "fv", "P0", "fv", "R1")]
    for k in (2, 3, 4, 5):
        out.append(("Q1", f"R{k} vs R1", "fv", "R1", "fv", f"R{k}"))
        out.append(("Q2", f"R{k} vs R{k}x", "fv", f"R{k}x", "fv", f"R{k}"))
    for k in (2, 3, 4):  # replication in the +note run (R5, R5x are shared, so not repeated)
        out.append(("Q1", f"R{k}+note vs R1", "fvn", "R1", "fvn", f"R{k}{NOTE}"))
        out.append(("Q2", f"R{k}+note vs R{k}x+note", "fvn", f"R{k}x{NOTE}", "fvn", f"R{k}{NOTE}"))
        out.append(("Q4", f"R{k}+note vs R{k}", "fv", f"R{k}", "fvn", f"R{k}{NOTE}"))
        out.append(("Q4", f"R{k}x+note vs R{k}x", "fv", f"R{k}x", "fvn", f"R{k}x{NOTE}"))
    return out


def load_scores() -> dict:
    """scores[run][author][(story, condition)] = {measure: value or None}."""
    scores: dict = {}
    for short, run in RUNS.items():
        for author in AUTHORS:
            rows = csv.DictReader(open(Path("outputs") / run / "measures" / author / "per_text.csv", encoding="utf-8"))
            scores.setdefault(short, {})[author] = {
                (r["story_key"], r["condition"]): {
                    m: (float(r[m]) if r[m] not in ("", "nan") else None) for m in MEASURES + LENGTH
                }
                for r in rows
            }
    return scores


def near_copies() -> dict:
    """near[run][author] = set of (story, condition) whose text is >= 0.95 similar to its draft (raw text)."""
    near: dict = {}
    for short, run in RUNS.items():
        for author in AUTHORS:
            records = [json.loads(line) for line in open(Path("outputs") / run / f"{author}.jsonl", encoding="utf-8")]
            ok = [r for r in records if r["status"] == "ok"]
            drafts = {r["story_key"]: r["result"]["text"] for r in ok if r["stage"] == "P0"}
            near.setdefault(short, {})[author] = {
                (r["story_key"], r["stage"])
                for r in ok
                if r["stage"].startswith("R") and similarity(drafts[r["story_key"]], r["result"]["text"]) >= NEAR_COPY
            }
    return near


def residualize(scores: dict) -> dict:
    """Sensitivity: each measure minus its fit on log(sentences), per author and run, mean added back."""
    out: dict = {}
    for short in scores:
        for author, table in scores[short].items():
            new = {key: dict(values) for key, values in table.items()}
            for m in MEASURES:
                keys = [k for k, v in table.items() if v[m] is not None and v["n_sentences"]]
                x = np.log([table[k]["n_sentences"] for k in keys])
                y = np.array([table[k][m] for k in keys])
                slope, intercept = np.polyfit(x, y, 1)
                for k, xi, yi in zip(keys, x, y, strict=True):
                    new[k][m] = yi - (intercept + slope * xi) + y.mean()
            out.setdefault(short, {})[author] = new
    return out


def bootstrap_ci(diffs_by_author: list[np.ndarray], rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of the mean difference, resampling stories within each author (vectorized)."""
    total = np.zeros(N_BOOT)
    for d in diffs_by_author:
        total += d[rng.integers(0, len(d), (N_BOOT, len(d)))].sum(axis=1)
    means = total / sum(len(d) for d in diffs_by_author)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def run_tests(scores: dict, near: dict | None, variant: str, rng: np.random.Generator) -> list[dict]:
    rows = []
    for question, label, run_a, cond_a, run_b, cond_b in comparisons():
        for m in MEASURES:
            per_author = {}
            for author in AUTHORS:
                ta, tb = scores[run_a][author], scores[run_b][author]
                stories = sorted({s for s, c in ta if c == cond_a} & {s for s, c in tb if c == cond_b})
                pairs = []
                for s in stories:
                    a, b = ta[(s, cond_a)][m], tb[(s, cond_b)][m]
                    if a is None or b is None:
                        continue
                    if near is not None and ((s, cond_a) in near[run_a][author] or (s, cond_b) in near[run_b][author]):
                        continue
                    human, draft = ta.get((s, "human"), {}).get(m), ta.get((s, "P0"), {}).get(m)
                    lengths = (tb[(s, cond_b)]["n_words"] - ta[(s, cond_a)]["n_words"],)
                    pairs.append((a, b, human, draft, lengths[0]))
                if pairs:
                    per_author[author] = np.array(pairs, dtype=float)
            groups = list(per_author.items()) + ([("all four", None)] if len(per_author) > 1 else [])
            for author, arr in groups:
                arrays = [per_author[a] for a in per_author] if arr is None else [arr]
                data = np.vstack(arrays)
                diffs = data[:, 1] - data[:, 0]
                n = len(diffs)
                if n < 5:
                    continue
                low, high = bootstrap_ci([d[:, 1] - d[:, 0] for d in arrays], rng)
                p = 1.0 if np.count_nonzero(diffs) == 0 else float(stats.wilcoxon(diffs).pvalue)
                human_mean, draft_mean = np.nanmean(data[:, 2]), np.nanmean(data[:, 3])
                human_se = np.nanstd(data[:, 2], ddof=1) / np.sqrt(np.sum(~np.isnan(data[:, 2])))
                gap = human_mean - draft_mean
                share = diffs.mean() / gap if abs(gap) > human_se else None
                rows.append(
                    {
                        "variant": variant,
                        "question": question,
                        "comparison": label,
                        "measure": m,
                        "author": author,
                        "n": n,
                        "mean_a": data[:, 0].mean(),
                        "mean_b": data[:, 1].mean(),
                        "mean_diff": diffs.mean(),
                        "ci_low": low,
                        "ci_high": high,
                        "d_z": diffs.mean() / diffs.std(ddof=1) if diffs.std(ddof=1) > 0 else 0.0,
                        "gap_share": share,
                        "mean_word_diff": data[:, 4].mean(),
                        "p": p,
                    }
                )
    for question in sorted({r["question"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["question"] == question]
        for i, adj in zip(idx, holm([rows[i]["p"] for i in idx]), strict=True):
            rows[i]["p_holm"] = adj
            rows[i]["significant"] = adj < 0.05
            share = rows[i]["gap_share"]
            rows[i]["meaningful"] = share is not None and abs(share) >= MEANINGFUL_GAP_SHARE
    return rows


def friedman(scores: dict) -> list[dict]:
    rows = []
    for short, conds in (("fv", ["R2", "R3", "R4", "R5"]), ("fvn", [f"R2{NOTE}", f"R3{NOTE}", f"R4{NOTE}", "R5"])):
        for author in AUTHORS:
            table = scores[short][author]
            for m in MEASURES:
                stories = sorted({s for s, c in table if c == "P0"})
                full = [
                    [table[(s, c)][m] for c in conds]
                    for s in stories
                    if all((s, c) in table and table[(s, c)][m] is not None for c in conds)
                ]
                res = stats.friedmanchisquare(*np.array(full).T)
                means = np.array(full).mean(axis=0)
                rows.append(
                    {"run": RUNS[short], "author": author, "measure": m, "n": len(full), "p": float(res.pvalue)}
                    | {f"mean_{c}": float(v) for c, v in zip(["R2", "R3", "R4", "R5"], means, strict=True)}
                )
    for i, adj in enumerate(holm([r["p"] for r in rows])):
        rows[i]["p_holm"] = adj
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(x, digits=4):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    scores = load_scores()
    near = near_copies()
    rows = run_tests(scores, None, "main", rng)
    rows += run_tests(residualize(scores), None, "length-residualized", rng)
    rows += run_tests(scores, near, "near-copies dropped", rng)
    write_csv(OUT / "tests.csv", rows)
    fr = friedman(scores)
    write_csv(OUT / "friedman.csv", fr)
    lines = [
        "# Paired tests of the per-text flattening scores",
        "",
        f"Plan: docs/analysis-plan-2026-12-02.md. Seed {SEED}.",
        "",
    ]
    for variant in ("main", "length-residualized", "near-copies dropped"):
        lines += [
            f"## {variant}",
            "",
            "| Q | comparison | measure | author | n | mean A | mean B | diff [95% CI] | d_z | gap share "
            "| words diff | p | p Holm |",
            "|" + "---|" * 13,
        ]
        for r in rows:
            if r["variant"] != variant:
                continue
            mark = (" **sig**" if r["significant"] else "") + (" **meaningful**" if r["meaningful"] else "")
            lines.append(
                f"| {r['question']} | {r['comparison']} | {r['measure']} | {r['author']} | {r['n']} | "
                f"{fmt(r['mean_a'])} | {fmt(r['mean_b'])} | {fmt(r['mean_diff'])} "
                f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | {fmt(r['d_z'], 2)} | "
                f"{fmt(r['gap_share'], 2) if r['gap_share'] is not None else '–'} | {fmt(r['mean_word_diff'], 0)} | "
                f"{fmt(r['p'], 4)} | {fmt(r['p_holm'], 4)}{mark} |"
            )
        lines.append("")
    lines += [
        "## Q3: Friedman test across R2-R5",
        "",
        "| run | author | measure | n | R2 | R3 | R4 | R5 | p | p Holm |",
        "|" + "---|" * 10,
    ]
    for r in fr:
        lines.append(
            f"| {r['run']} | {r['author']} | {r['measure']} | {r['n']} | {fmt(r['mean_R2'])} | {fmt(r['mean_R3'])} | "
            f"{fmt(r['mean_R4'])} | {fmt(r['mean_R5'])} | {fmt(r['p'], 4)} | {fmt(r['p_holm'], 4)} |"
        )
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}: {len(rows)} test rows, {len(fr)} Friedman rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
