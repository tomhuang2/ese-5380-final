"""Render markdown tables from the CSV outputs so report numbers are tied to the data.

Usage: python scripts/make_tables.py results/dev > results/dev/tables.md
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable when run as a script

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.plots import label  # noqa: E402

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results/dev")
summary = pd.read_csv(res / "summary.csv")
per_seed = pd.read_csv(res / "per_seed_metrics.csv")
paired = pd.read_csv(res / "paired_differences.csv")
cfg = json.loads((res / "config.json").read_text())
# Tuning outputs (alpha, CUSUM grids, selected_params.json) live with the development results only.
alpha = (pd.read_csv(res / "alpha_selection_summary.csv").sort_values("alpha")
         if (res / "alpha_selection_summary.csv").exists() else None)
params = (json.loads((res / "selected_params.json").read_text()) if (res / "selected_params.json").exists()
          else cfg["params"])
is_final = bool(cfg.get("final_seeds_touched"))
COND = {"abrupt": "Abrupt", "gradual": "Gradual", "none": "No shift"}
MET = {"overall_mae": "Overall MAE", "post_change_mae": "Post-change MAE", "pre_change_mae": "Pre-change MAE"}
n_seeds = int(summary.n_seeds.iloc[0])
seeds = f"{'final' if is_final else 'development'} seeds {cfg['seeds'][0]}-{cfg['seeds'][-1]}"


def cell(cond, pol, metric, nd=3):
    r = summary[(summary.condition == cond) & (summary.policy == pol) & (summary.metric == metric)].iloc[0]
    return f"{r['mean']:.{nd}f} [{r['ci_low']:.{nd}f}, {r['ci_high']:.{nd}f}]"


def refits(cond, pol):
    v = per_seed[(per_seed.condition == cond) & (per_seed.policy == pol)].n_refits
    return f"{v.mean():.0f}" if v.min() == v.max() else f"{v.mean():.1f} (max {v.max()})"


def n_cases(metric):
    r = summary[(summary.policy == cfg["policies"][0]) & (summary.metric == metric)]
    return int(r.n_scored_total.iloc[0])


# ------------------------------------------------------------------ Table 1
print(f"### Table 1. One-step MAE by policy and condition ({seeds}, n = {n_seeds} seeds)\n")
print("Units: same as y (innovation SD 1). Cell = mean of per-seed MAE [95% percentile-bootstrap CI over seeds]. "
      f"Test hours {cfg['splits']['test'][0]}-{cfg['splits']['test'][1]} (0-based). Scored cases per seed: overall "
      f"{n_cases('overall_mae') // n_seeds}, pre-change {n_cases('pre_change_mae') // n_seeds}, post-change "
      f"{n_cases('post_change_mae') // n_seeds}. Refit budget for CUSUM = {params.get('cusum_budget', 9)} (the periodic count). "
      + ("Final seeds: all parameters were frozen on development seeds before these seeds were generated.\n" if is_final
         else "CUSUM rows are in-sample for its (k, h) selection on these seeds.\n"))
print("| Condition | Model · policy | Refits (actual) | Overall MAE (h 1000-1999) | Pre-change MAE (h 1000-1199) | Post-change MAE (h 1200-1399) |")
print("|---|---|---|---|---|---|")
for cond in cfg["conditions"]:
    for pol in cfg["policies"]:
        print(f"| {COND[cond]} | {label(pol)} | {refits(cond, pol)} | {cell(cond, pol, 'overall_mae')} | "
              f"{cell(cond, pol, 'pre_change_mae')} | {cell(cond, pol, 'post_change_mae')} |")

# ------------------------------------------------------------------ Table 2
PAIRS = [("cusum", "periodic", "CUSUM vs periodic, ridge AR (main question)"),
         ("ss_cusum", "ss_periodic", "CUSUM vs periodic, state-space"),
         ("periodic", "frozen", "Periodic vs frozen, ridge AR"),
         ("ss_periodic", "ss_frozen", "Periodic vs frozen, state-space"),
         ("ss_frozen", "frozen", "State-space vs ridge AR, both frozen"),
         ("ss_cusum", "cusum", "State-space vs ridge AR, both CUSUM")]
print(f"\n### Table 2. Paired differences on common seeds (first minus second; negative = first is better; n = {n_seeds})\n")
print("| Comparison | Condition | Overall MAE diff [95% CI] | Seeds better | Post-change MAE diff [95% CI] | Seeds better |")
print("|---|---|---|---|---|---|")
for pol, ref, text in PAIRS:
    if pol not in cfg["policies"] or ref not in cfg["policies"]:
        continue
    for cond in cfg["conditions"]:
        cells = []
        for metric in ("overall_mae", "post_change_mae"):
            r = paired[(paired.condition == cond) & (paired.policy == pol) & (paired.reference == ref) & (paired.metric == metric)].iloc[0]
            cells += [f"{r.mean_diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]", f"{round(r.share_seeds_better * n_seeds)}/{n_seeds}"]
        print(f"| {text} | {COND[cond]} | " + " | ".join(cells) + " |")

# ------------------------------------------------------------------ Table 3
if alpha is not None:
    print(f"\n### Table 3. Ridge penalty selection on the chronological validation segment (hours {cfg['splits']['validation'][0]}-"
          f"{cfg['splits']['validation'][1]}; model fit on hours 24-{cfg['splits']['train'][1]}; n = {int(alpha.n_seeds.iloc[0])} development seeds)\n")
    print("| alpha | Mean validation MAE | 95% CI |")
    print("|---|---|---|")
    for _, r in alpha.iterrows():
        mark = " (selected)" if r.alpha == params["alpha"] else ""
        print(f"| {r.alpha:g}{mark} | {r.val_mae_mean:.4f} | [{r.ci_low:.4f}, {r.ci_high:.4f}] |")
else:
    print(f"\n### Frozen parameters used (selected on development seeds; see results/dev/tables.md for the selection tables)\n")
    print(f"alpha = {params['alpha']:g}; ridge CUSUM k = {params['k']:g}, h = {params['h']:g}; state-space CUSUM k = "
          f"{params['ss_k']:g}, h = {params['ss_h']:g}; refit budget {params.get('cusum_budget', 9)}.")
print(f"\nCUSUM residual scales (pooled one-step validation residual SD): ridge {params['sigma_val']:.4f}"
      + (f", state-space {params['ss_sigma_val']:.4f} (state-space validation MAE {params['ss_val_mae_mean']:.4f})."
         if "ss_sigma_val" in params else "."))
ss_scale = res / "ss_scale_per_seed.csv"
if ss_scale.exists():
    lam = pd.read_csv(ss_scale).lam.value_counts().sort_index()
    print("State-space level-variance ratio fitted on the training segment (hours 24-499), seeds per value: "
          + ", ".join(f"lam = {k:g}: {v}" for k, v in lam.items()) + ".")

# ------------------------------------------------------------------ Table 4
for mdl, pre in (("Ridge AR", ""), ("State-space", "ss_")):
    f = res / f"{pre}cusum_selection_summary.csv"
    if not f.exists():
        continue
    g = pd.read_csv(f)
    print(f"\n### Table 4{'a' if pre == '' else 'b'}. CUSUM (k, h) selection, {mdl} ({seeds}; criterion = mean overall MAE "
          "over the three conditions; selection data, so in-sample)\n")
    print("| Rank | k | h | Criterion | Mean refits | Refits before the change | Refits, no-shift condition | Share of runs hitting the budget (abrupt) |")
    print("|---|---|---|---|---|---|---|---|")
    for _, r in g.iterrows():
        rank = "periodic (reference)" if np.isnan(r["rank"]) else f"{int(r['rank'])}{' (selected)' if r['rank'] == 1 else ''}"
        k = "" if np.isnan(r.k) else f"{r.k:g}"
        h = "" if np.isnan(r.h) else f"{r.h:g}"
        print(f"| {rank} | {k} | {h} | {r.criterion:.4f} | {r.mean_refits:.2f} | {r.refits_pre_change_abrupt:.2f} | "
              f"{r.refits_none:.2f} | {r.share_hit_budget_abrupt:.2f} |")

# ------------------------------------------------------------------ Table 5
rec_f, recp_f = res / "recovery_summary.csv", res / "recovery_paired.csv"
if rec_f.exists():
    rec_all, recp_all = pd.read_csv(rec_f), pd.read_csv(recp_f)
    fmt = lambda v: "censored" if np.isinf(v) else f"{v:.0f}"
    for part, (factor, rec) in zip("ab", sorted(rec_all.groupby("factor"), key=lambda kv: not bool(kv[1].primary.iloc[0]))):
        recp = recp_all[recp_all.factor == factor]
        thr = rec.threshold.iloc[0]
        role = "primary rule" if rec.primary.iloc[0] else "secondary margin"
        print(f"\n### Table 5{part}. Recovery after the abrupt change, margin {factor:g} ({role}; {seeds})\n")
        print(f"Recovery = hours after hour 1200 at which the 50-h rolling MAE starts a run of 25 consecutive hours below "
              f"{thr:.3f} ({factor:g} x the development validation MAE); the search starts at the first fully post-change "
              "window (hour 1249), so the minimum is 49. Censored = no such run before hour 1999; censored runs count as "
              "+inf, so the median is still defined while fewer than half are censored.\n")
        print("| Model · policy | Median recovery, h [95% CI] | Censored | Earlier than periodic (same model) / tied / later |")
        print("|---|---|---|---|")
        for _, r in rec.iterrows():
            ref = "ss_periodic" if r.policy.startswith("ss_") else "periodic"
            q = recp[(recp.policy == r.policy) & (recp.reference == ref)]
            cmp_txt = "" if q.empty else f"{int(q.n_earlier.iloc[0])} / {int(q.n_tied.iloc[0])} / {int(q.n_later.iloc[0])}"
            print(f"| {label(r.policy)} | {fmt(r.median_hours)} [{fmt(r.ci_low)}, {fmt(r.ci_high)}] | "
                  f"{int(r.n_censored)}/{int(r.n_seeds)} | {cmp_txt} |")
