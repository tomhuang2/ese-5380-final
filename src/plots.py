"""Figures.  Usage: ``python -m src.plots --results results/dev --out results/dev/figures``.

Static matplotlib renderings of the CSV summaries written by ``src.experiment``.
Encoding used in every figure: colour = retraining policy (frozen / periodic / CUSUM);
line style or marker = forecasting model (solid / circle = ridge AR, dashed / diamond =
state-space); grey = naive references.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLOR = {"frozen": "#2a78d6", "periodic": "#eb6834", "cusum": "#1baf7a",
         "persistence": "#898781", "seasonal_naive": "#52514e"}
BASE_LABEL = {"frozen": "Frozen", "periodic": "Periodic", "cusum": "CUSUM-triggered",
              "persistence": "Persistence (reference)", "seasonal_naive": "Seasonal naive (reference)"}
MODEL_LABEL = {"ridge": "Ridge AR", "ss": "State-space"}
MODEL_TITLE = {"ridge": "Ridge AR (baseline model)", "ss": "State-space model (moving level)"}
ORDER = ["frozen", "periodic", "cusum", "ss_frozen", "ss_periodic", "ss_cusum", "persistence", "seasonal_naive"]
REFERENCES = ("persistence", "seasonal_naive")
SHORT_TITLE = {"abrupt": "Abrupt shift", "gradual": "Gradual shift", "none": "No shift (control)"}
COND_TITLE = {"abrupt": "Abrupt shift (mean 0 -> 2 at hour 1200)",
              "gradual": "Gradual shift (mean 0 -> 2 over hours 1200-1399)",
              "none": "No shift (control)"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def base(pol: str) -> str:
    return pol[3:] if pol.startswith("ss_") else pol


def model_of(pol: str) -> str:
    return "ref" if pol in REFERENCES else ("ss" if pol.startswith("ss_") else "ridge")


def label(pol: str) -> str:
    m = model_of(pol)
    return BASE_LABEL[base(pol)] if m == "ref" else f"{MODEL_LABEL[m]} · {BASE_LABEL[base(pol)]}"


def linestyle(pol: str):
    return (0, (4, 2)) if model_of(pol) == "ss" else "-"


def marker(pol: str) -> str:
    return "D" if model_of(pol) == "ss" else "o"


def _refit_text(summary: pd.DataFrame, cond: str, pol: str) -> str:
    row = summary[(summary.condition == cond) & (summary.policy == pol) & (summary.metric == "n_refits")]
    if row.empty or model_of(pol) == "ref":
        return BASE_LABEL[base(pol)]
    m = float(row["mean"].iloc[0])
    txt = f"{m:.0f} refits" if abs(m - round(m)) < 1e-9 else f"{m:.1f} refits, mean"
    return f"{BASE_LABEL[base(pol)]} ({txt})"


def _save(fig, out: Path, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def fig_rolling_mae(curves: pd.DataFrame, summary: pd.DataFrame, cfg: dict, out: Path,
                    conditions=("abrupt", "gradual"), xlim=(-150, 500), seed_label="development seeds"):
    present = list(curves.policy.unique())
    models = [m for m in ("ridge", "ss") if any(model_of(p) == m for p in present)]
    refs = [p for p in REFERENCES if p in present]
    fig, axes = plt.subplots(len(models), len(conditions), figsize=(10.5, 3.3 * len(models) + 0.5),
                             sharey=True, squeeze=False)
    for i, mdl in enumerate(models):
        pols = [p for p in ORDER if p in present and model_of(p) == mdl] + refs
        for j, cond in enumerate(conditions):
            ax = axes[i, j]
            sub = curves[curves.condition == cond]
            for pol in pols:
                d = sub[sub.policy == pol].sort_values("rel_hour")
                d = d[(d.rel_hour >= xlim[0]) & (d.rel_hour <= xlim[1])]
                ref = model_of(pol) == "ref"
                ax.fill_between(d.rel_hour, d.ci_low, d.ci_high, color=COLOR[base(pol)], alpha=0.06 if ref else 0.14, lw=0)
                ax.plot(d.rel_hour, d["mean"], color=COLOR[base(pol)], lw=1.2 if ref else 1.9, ls=linestyle(pol),
                        label=_refit_text(summary, cond, pol))
            ax.axvline(0, color=INK2, lw=0.9)
            for rt in cfg["splits"]["periodic_refit_times"]:
                rel = rt - C.CHANGE_INDEX
                if xlim[0] <= rel <= xlim[1]:
                    ax.plot([rel, rel], [0, 1], transform=ax.get_xaxis_transform(), color=COLOR["periodic"], lw=0.8, alpha=0.3)
            ax.set_title(f"{MODEL_LABEL[mdl]}  |  {SHORT_TITLE[cond]}", loc="left", fontsize=10)
            ax.set_xlim(*xlim)
            if i == len(models) - 1:
                ax.set_xlabel("Hours relative to regime change (0 = hour 1200)")
            if j == 0:
                ax.set_ylabel(f"{C.ROLLING_HOURS}-hour rolling MAE")
            if j == len(conditions) - 1:
                ax.legend(loc="upper right", fontsize=8)
    n_seeds = int(curves.n_seeds.iloc[0])
    fig.suptitle(f"Rolling one-step MAE around the change  |  mean and 95% bootstrap CI over {n_seeds} {seed_label}; "
                 "faint orange lines = periodic refit hours", x=0.01, ha="left", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out, "fig1_rolling_mae")


def fig_mae_intervals(summary: pd.DataFrame, out: Path, conditions=("abrupt", "gradual", "none"),
                      seed_label="development seeds"):
    pols = [p for p in ORDER if p in summary.policy.unique()]
    metrics = [("overall_mae", "Overall test MAE (1000 scored hours per seed)"),
               ("post_change_mae", f"Post-change MAE (hours {C.CHANGE_INDEX}-{C.CHANGE_INDEX + C.POST_CHANGE_HOURS - 1}, "
                                   f"{C.POST_CHANGE_HOURS} per seed)")]
    fig, axes = plt.subplots(len(metrics), len(conditions), figsize=(10.5, 1.2 + 0.42 * len(pols) * len(metrics)),
                             sharex="row", sharey=True, squeeze=False)
    for i, (metric, mlabel) in enumerate(metrics):
        sub_all = summary[summary.metric == metric]
        lo_all, hi_all = sub_all.ci_low.min(), sub_all.ci_high.max()
        for j, cond in enumerate(conditions):
            ax = axes[i, j]
            for yi, pol in enumerate(pols):
                row = summary[(summary.condition == cond) & (summary.policy == pol) & (summary.metric == metric)]
                if row.empty:
                    continue
                m, lo, hi = row["mean"].iloc[0], row["ci_low"].iloc[0], row["ci_high"].iloc[0]
                c = COLOR[base(pol)]
                ax.plot([lo, hi], [-yi, -yi], color=c, lw=1.9, solid_capstyle="round")
                ax.plot([m], [-yi], marker=marker(pol), ms=6, color=c, mec=SURFACE, mew=1.1)
                ax.text(hi + 0.004, -yi, f"{m:.3f}", va="center", ha="left", fontsize=7.5, color=INK2)
            ax.set_yticks([-k for k in range(len(pols))])
            ax.set_yticklabels([label(p).replace(" (reference)", "") for p in pols], fontsize=8)
            ax.set_ylim(-len(pols) + 0.4, 0.6)
            ax.grid(axis="y", visible=False)
            ax.set_xlim(lo_all - 0.01, hi_all + 0.06)
            if i == 0:
                ax.set_title(SHORT_TITLE[cond], loc="left")
            if j == 0:
                ax.set_ylabel(mlabel.split(" (")[0], color=INK)
            if i == len(metrics) - 1:
                ax.set_xlabel("MAE (units of y)")
    n_seeds = int(summary.n_seeds.iloc[0])
    fig.suptitle(f"Mean of per-seed MAE over {n_seeds} {seed_label} (circle = ridge AR, diamond = state-space); "
                 f"bar = 95% bootstrap CI over seeds.\nTop row: {metrics[0][1]}.  Bottom row: {metrics[1][1]}.",
                 x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, out, "fig2_mae_intervals")


def fig_trajectory(example: pd.DataFrame, refits: pd.DataFrame, out: Path, cond="abrupt", model="ridge",
                   span=(1100, 1500), seed_kind="development"):
    ex = example[example.condition == cond]
    seed = int(ex.seed.iloc[0])
    pols = [p for p in ORDER if p in ex.policy.unique() and model_of(p) == model]
    if not pols:
        return
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    base_rows = ex[ex.policy == pols[0]].sort_values("target")
    base_rows = base_rows[(base_rows.target >= span[0]) & (base_rows.target <= span[1])]
    ax.plot(base_rows.target, base_rows.y, color=MUTED, lw=0.9, alpha=0.8, label="Observed y")
    ax.plot(base_rows.target, base_rows.mu, color=INK, lw=1.0, label="True regime mean (evaluation only)")
    for k, pol in enumerate(pols):
        d = ex[ex.policy == pol].sort_values("target")
        d = d[(d.target >= span[0]) & (d.target <= span[1])]
        ax.plot(d.target, d.y_pred, color=COLOR[base(pol)], lw=1.6, ls=linestyle(pol), label=f"{BASE_LABEL[base(pol)]} forecast")
        rts = refits[(refits.seed == seed) & (refits.condition == cond) & (refits.policy == pol)].refit_time
        for rt in rts:
            if span[0] <= rt <= span[1]:
                y0 = 0.02 + 0.05 * k
                ax.plot([rt, rt], [y0, y0 + 0.04], transform=ax.get_xaxis_transform(), color=COLOR[base(pol)], lw=1.8)
    ax.axvline(C.CHANGE_INDEX, color=INK2, lw=0.9)
    ax.set_xlim(*span)
    ax.set_xlabel("Hour (0-based index); short ticks at the bottom mark refit hours (one row per policy)")
    ax.set_ylabel("y")
    ax.set_title(f"Illustrative trajectory, {MODEL_TITLE[model]}: {seed_kind} seed {seed} (first {seed_kind} seed, chosen "
                 f"before running), {cond} condition", loc="left", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    _save(fig, out, f"fig3_trajectory_{cond}_{model}")


def fig_cost_accuracy(res: Path, summary: pd.DataFrame, params: dict, out: Path, conditions=("abrupt", "gradual", "none")):
    """Overall MAE against mean refits for every CUSUM grid setting (development seeds = selection data)."""
    grids = {m: res / f"{'ss_' if m == 'ss' else ''}cusum_selection_summary.csv" for m in ("ridge", "ss")}
    grids = {m: pd.read_csv(p) for m, p in grids.items() if p.exists()}
    if not grids:
        return
    fig, axes = plt.subplots(1, len(conditions), figsize=(10.5, 3.6), sharey=False, squeeze=False)
    for j, cond in enumerate(conditions):
        ax = axes[0, j]
        for mdl, g in grids.items():
            pre = "ss_" if mdl == "ss" else ""
            cus = g[g.policy == f"{pre}cusum"]
            mk = "D" if mdl == "ss" else "o"
            ax.scatter(cus[f"refits_{cond}"], cus[f"overall_mae_{cond}"], s=26, marker=mk, facecolor="none",
                       edgecolor=COLOR["cusum"], lw=1.1, zorder=3,
                       label=f"{MODEL_LABEL[mdl]} · CUSUM grid (k, h)" if j == 0 else None)
            sel = cus[(cus.k == params.get(f"{pre}k")) & (cus.h == params.get(f"{pre}h"))]
            ax.scatter(sel[f"refits_{cond}"], sel[f"overall_mae_{cond}"], s=70, marker=mk, color=COLOR["cusum"],
                       edgecolor=INK, lw=1.0, zorder=4, label=f"{MODEL_LABEL[mdl]} · selected CUSUM" if j == 0 else None)
            per = g[g.policy == f"{pre}periodic"]
            ax.scatter(per[f"refits_{cond}"], per[f"overall_mae_{cond}"], s=60, marker=mk, color=COLOR["periodic"],
                       edgecolor=SURFACE, zorder=4, label=f"{MODEL_LABEL[mdl]} · periodic" if j == 0 else None)
            fr = summary[(summary.condition == cond) & (summary.policy == f"{pre}frozen") & (summary.metric == "overall_mae")]
            if not fr.empty:
                ax.scatter([0], fr["mean"], s=60, marker=mk, color=COLOR["frozen"], edgecolor=SURFACE, zorder=4,
                           label=f"{MODEL_LABEL[mdl]} · frozen" if j == 0 else None)
        ax.set_title(SHORT_TITLE[cond] + ("  (y-axis zoomed: range ~0.006)" if cond == "none" else ""), loc="left")
        ax.set_xlabel("Mean refits per 1000-hour test span")
        if j == 0:
            ax.set_ylabel("Overall test MAE (mean over seeds)")
        ax.set_xlim(-0.6, 9.8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Accuracy versus refit cost on development seeds (the CUSUM grid is the selection data, so these points "
                 "are in-sample for tuning)", x=0.01, ha="left", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    _save(fig, out, "fig4_cost_accuracy")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/dev")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    res = Path(args.results)
    out = Path(args.out) if args.out else res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((res / "config.json").read_text())
    params_file = res / "selected_params.json"                  # tuning outputs live with the development results
    params = json.loads(params_file.read_text()) if params_file.exists() else cfg["params"]
    kind = "final" if cfg.get("final_seeds_touched") else "development"
    summary = pd.read_csv(res / "summary.csv")
    curves = pd.read_csv(res / "rolling_mae_summary.csv")
    example = pd.read_csv(res / "example_trajectory.csv")
    refits = pd.read_csv(res / "refit_times.csv")
    conds = [c for c in ("abrupt", "gradual") if c in curves.condition.unique()]
    fig_rolling_mae(curves, summary, cfg, out, conditions=conds, seed_label=f"{kind} seeds")
    fig_mae_intervals(summary, out, conditions=[c for c in ("abrupt", "gradual", "none") if c in summary.condition.unique()],
                      seed_label=f"{kind} seeds")
    for cond in conds:
        for mdl in ("ridge", "ss"):
            fig_trajectory(example, refits, out, cond=cond, model=mdl, seed_kind=kind)
    fig_cost_accuracy(res, summary, params, out)                # development only (needs the selection grids)
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
