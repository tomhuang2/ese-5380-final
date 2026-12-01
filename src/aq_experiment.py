"""Air Quality experiment: retraining policies on a real sensor series with suspected drift.

Sub-commands::

    python -m src.aq_experiment develop [--out results/air_quality]
    python -m src.aq_experiment test --confirm-frozen [--out results/air_quality]

Protocol (approved 2026-11-25; constants in ``src/config.py``)

* Target ``PT08.S1(CO)``, forecast 1 h ahead from lags 1, 2, 3 and 24 of the causally
  forward-filled series.  A missing target is never scored and never reaches a detector.
* Chronological split of the 9357-hour grid: train 0-5613, validation 5614-7484, test 7485-9356.
* Every fit uses the trailing 720 hours.  Periodic refits weekly (every 168 h), which gives 11
  refits in the validation rehearsal and in the test; CUSUM is capped at the same 11.
* ``develop``: a full rehearsal of the protocol on the validation period, with the arrays
  physically cut at the end of validation, so no test hour exists in memory.  It chooses the
  ridge alpha (frozen-model validation MAE) and each model's CUSUM (k, h) (validation MAE; ties ->
  fewer refits, then larger h), using the same (k, h) grid as the simulation.
* CUSUM scale: the model's own one-step noise SD at the shared initial fit of the span (ridge:
  residual SD with p + 1 degrees of freedom removed; state-space: the ML estimate of sigma), so it
  uses only the 720 hours before the span.  The same rule is used in the rehearsal and the test.
* ``test --confirm-frozen``: one run of every policy on the reserved test period with the frozen
  parameters, logged in ``test_run.json``; a rerun with different parameters is refused unless a
  reason is given (and recorded).  Uncertainty: circular moving-block bootstrap over 168-hour
  blocks of hourly (paired) absolute errors.
* No change time is known in real data: CUSUM refits are reported as *suspected* changes, and no
  recovery time is computed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_backtest
from .data import CSV_SHA256, TARGET, causal_ffill, hourly_series, load_raw
from .detectors import TwoSidedCUSUM
from .experiment import versions
from .features import trailing_window
from .metrics import block_bootstrap, mae, rolling_mae
from .models import PersistenceForecaster, RidgeForecaster, SeasonalNaiveForecaster
from .plots import COLOR, INK2, MODEL_TITLE, base, label, linestyle, model_of
from .policies import CUSUMPolicy, FrozenPolicy, PeriodicPolicy, periodic_refit_times
from .statespace import StateSpaceForecaster

MODELS = {"ridge": "", "ss": "ss_"}
POLICIES = ("frozen", "periodic", "cusum", "ss_frozen", "ss_periodic", "ss_cusum", "persistence", "seasonal_naive")
REFS = ("persistence", "seasonal_naive")
KEY_PAIRS = [("cusum", "periodic", "CUSUM vs periodic, ridge AR (main question)"),
             ("ss_cusum", "ss_periodic", "CUSUM vs periodic, state-space"),
             ("periodic", "frozen", "Periodic vs frozen, ridge AR"),
             ("ss_periodic", "ss_frozen", "Periodic vs frozen, state-space"),
             ("ss_frozen", "frozen", "State-space vs ridge AR, both frozen"),
             ("ss_cusum", "cusum", "State-space vs ridge AR, both CUSUM")]
DEV_CRITERION = ("validation MAE over the observed targets of hours {s}..{e}; ties -> fewer refits, then larger h")
VOLATILE = ("created", "versions", "fingerprint")


# --------------------------------------------------------------------------- data and spans
def load_series():
    s = hourly_series(load_raw())
    y = s.to_numpy(dtype=float)
    return y, causal_ffill(y), s.index


def spans(n: int):
    """(start, end) of the validation rehearsal span and of the reserved test span (inclusive)."""
    tr_end, va_end = C.aq_split_bounds(n)
    return (tr_end + 1, va_end), (va_end + 1, n - 1)


def budget_for(start: int, end: int) -> int:
    return len(periodic_refit_times(start, end, C.AQ_PERIODIC_EVERY))


def params_fingerprint(params: dict) -> str:
    core = {k: v for k, v in params.items() if k not in VOLATILE}
    return hashlib.sha256(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()


# --------------------------------------------------------------------------- policies
def initial_scale(model: str, y, y_feat, start: int, alpha: float) -> float:
    """CUSUM scale: the model's own one-step noise SD at the shared initial fit (720 h before ``start``)."""
    X, Y = trailing_window(y[:start], start - 1, C.AQ_WINDOW, C.LAGS, y_feat[:start])
    if model == "ridge":
        obs = ~np.isnan(Y)
        fc = RidgeForecaster(alpha).fit(X, Y)
        res = Y[obs] - fc.predict(X[obs])
        return float(np.sqrt(np.sum(res ** 2) / (obs.sum() - X.shape[1] - 1)))
    fc = StateSpaceForecaster().fit(X, Y)
    return float(np.sqrt(fc.sigma2) * fc.s)


def make(policy: str, params: dict, scale: dict, budget: int, start: int):
    mdl, b = model_of(policy), base(policy)
    if policy == "persistence":
        fc, pol = PersistenceForecaster(), FrozenPolicy()
    elif policy == "seasonal_naive":
        fc, pol = SeasonalNaiveForecaster(), FrozenPolicy()
    else:
        fc = RidgeForecaster(params["alpha"]) if mdl == "ridge" else StateSpaceForecaster()
        if b == "frozen":
            pol = FrozenPolicy()
        elif b == "periodic":
            pol = PeriodicPolicy(C.AQ_PERIODIC_EVERY, start)
        elif b == "cusum":
            pre = MODELS[mdl]
            pol = CUSUMPolicy(TwoSidedCUSUM(params[f"{pre}k"], params[f"{pre}h"], scale[mdl]), budget)
        else:
            raise ValueError(f"unknown policy {policy!r}")
    pol.name = policy
    return fc, pol


def run_policy(policy, y, y_feat, start, end, params, scale, budget):
    fc, pol = make(policy, params, scale, budget, start)
    return run_backtest(y, fc, pol, test_start=start, test_end=end, window=C.AQ_WINDOW, y_features=y_feat)


# --------------------------------------------------------------------------- development rehearsal
def develop(y, y_feat, k_grid=C.CUSUM_K_GRID, h_grid=C.CUSUM_H_GRID, alpha_grid=C.ALPHA_GRID):
    """Rehearse the protocol on the validation period and select alpha and each model's (k, h).

    The arrays are cut at the end of validation before anything runs, so test hours cannot be read.
    """
    (start, end), _ = spans(len(y))
    yd = np.array(y[: end + 1], dtype=float)                    # physical cut at the end of validation
    fd = np.array(y_feat[: end + 1], dtype=float)
    budget = budget_for(start, end)
    rows = []
    for a in alpha_grid:
        r = run_backtest(yd, RidgeForecaster(a), FrozenPolicy(), test_start=start, test_end=end,
                         window=C.AQ_WINDOW, y_features=fd)
        rows.append(dict(alpha=a, val_mae=mae(r.residuals), n_scored=int(np.sum(~np.isnan(r.residuals)))))
    alpha_df = pd.DataFrame(rows).sort_values(["val_mae", "alpha"]).reset_index(drop=True)
    params = dict(alpha=float(alpha_df.alpha.iloc[0]))
    scale = {m: initial_scale(m, yd, fd, start, params["alpha"]) for m in MODELS}
    grid = []
    for mdl, pre in MODELS.items():
        configs = [(f"{pre}frozen", np.nan, np.nan), (f"{pre}periodic", np.nan, np.nan)]
        configs += [(f"{pre}cusum", k, h) for k in k_grid for h in h_grid]
        for pol_name, k, h in configs:
            p = dict(params, **{f"{pre}k": k, f"{pre}h": h})
            r = run_policy(pol_name, yd, fd, start, end, p, scale, budget)
            grid.append(dict(model=mdl, policy=pol_name, k=k, h=h, val_mae=mae(r.residuals), n_refits=r.n_refits,
                             n_alarms=r.policy_summary.get("n_alarms", np.nan),
                             init_lam=r.fit_log[0].get("lam", np.nan),
                             refit_times=";".join(map(str, r.refit_times))))
    for ref in REFS:
        r = run_policy(ref, yd, fd, start, end, params, scale, budget)
        grid.append(dict(model="ref", policy=ref, k=np.nan, h=np.nan, val_mae=mae(r.residuals), n_refits=0,
                         n_alarms=np.nan, init_lam=np.nan, refit_times=""))
    grid_df = pd.DataFrame(grid)
    for mdl, pre in MODELS.items():
        cus = grid_df[grid_df.policy == f"{pre}cusum"].assign(neg_h=lambda d: -d.h)
        best = cus.sort_values(["val_mae", "n_refits", "neg_h"]).iloc[0]
        params[f"{pre}k"], params[f"{pre}h"] = float(best.k), float(best.h)
    params.update(window=C.AQ_WINDOW, periodic_every=C.AQ_PERIODIC_EVERY, budget=budget, lags=list(C.LAGS),
                  dev_span=[start, end], dev_scale=scale, alpha_grid=list(map(float, alpha_grid)),
                  cusum_k_grid=list(map(float, k_grid)), cusum_h_grid=list(map(float, h_grid)),
                  criterion=DEV_CRITERION.format(s=start, e=end),
                  scale_rule="CUSUM scale = the model's own one-step noise SD at the shared initial fit on the 720 h "
                             "before the span (ridge: residual SD, p + 1 degrees of freedom removed; state-space: ML "
                             "estimate of sigma)",
                  data_csv_sha256=CSV_SHA256, target=TARGET)
    return params, alpha_df, grid_df


# --------------------------------------------------------------------------- reporting helpers
def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def fig_rolling(results: dict, index, start: int, end: int, title: str, stem: Path):
    models = [m for m in MODELS if any(model_of(p) == m for p in results)]
    fig, axes = plt.subplots(len(models), 1, figsize=(10.5, 3.1 * len(models) + 0.5), sharex=True, squeeze=False)
    ts = index[start: end + 1]
    for i, mdl in enumerate(models):
        ax = axes[i, 0]
        # Seasonal naive is left out of the figure: its error is several times larger and would flatten the
        # comparison; it is reported in the tables.
        pols = [p for p in POLICIES if p in results and (model_of(p) == mdl or p == "persistence")]
        lo_y, hi_y = np.inf, -np.inf
        for k, pol in enumerate(pols):
            r = results[pol]
            ref = pol in REFS
            roll = rolling_mae(r.residuals, C.AQ_ROLLING_HOURS)
            lo_y, hi_y = min(lo_y, np.nanmin(roll)), max(hi_y, np.nanmax(roll))
            ax.plot(ts, roll, color=COLOR[base(pol)], lw=1.1 if ref else 1.8,
                    ls=linestyle(pol), label=label(pol) if ref else f"{label(pol).split(' · ')[-1]} ({r.n_refits} refits)")
            if not ref:
                for t in r.refit_times:
                    y0 = 0.02 + 0.045 * k
                    ax.plot([index[t], index[t]], [y0, y0 + 0.035], transform=ax.get_xaxis_transform(),
                            color=COLOR[base(pol)], lw=1.6)
        rng = hi_y - lo_y
        ax.set_ylim(lo_y - 0.45 * rng, hi_y + 0.35 * rng)       # room for refit ticks below and the legend above
        ax.set_title(MODEL_TITLE[mdl], loc="left")
        ax.set_ylabel(f"{C.AQ_ROLLING_HOURS}-h rolling MAE\n(sensor units)")
        ax.legend(loc="upper left", fontsize=8, ncol=4)
    axes[-1, 0].set_xlabel("Time (hourly); short ticks at the bottom = refit hours, one row per policy")
    fig.suptitle(title, x=0.01, ha="left", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def write_develop(params, alpha_df, grid_df, y, y_feat, index, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    params = dict(params, created=datetime.now(timezone.utc).isoformat(timespec="seconds"), versions=versions())
    params["fingerprint"] = params_fingerprint(params)
    (out / "aq_selected_params.json").write_text(json.dumps(params, indent=2))
    alpha_df.to_csv(out / "dev_alpha_selection.csv", index=False)
    grid_df.to_csv(out / "dev_policy_grid.csv", index=False)
    (start, end), _ = spans(len(y))
    yd, fd = np.array(y[: end + 1], float), np.array(y_feat[: end + 1], float)
    res = {p: run_policy(p, yd, fd, start, end, params, params["dev_scale"], params["budget"]) for p in POLICIES}
    fig_rolling(res, index, start, end,
                f"Air Quality validation rehearsal (development data, {index[start]:%Y-%m-%d} to {index[end]:%Y-%m-%d}): "
                f"{C.AQ_ROLLING_HOURS}-h rolling MAE of the selected policies", out / "figures" / "fig_aq_dev_rolling")
    L = [f"## Air Quality development rehearsal (validation hours {start}-{end}, {index[start]} to {index[end]})", "",
         f"Target {TARGET}; 1-h ahead; lags {list(C.LAGS)}; trailing {C.AQ_WINDOW}-h fit window; periodic every "
         f"{C.AQ_PERIODIC_EVERY} h = {params['budget']} refits; CUSUM budget {params['budget']}. Criterion: {params['criterion']}. "
         f"Scored validation targets: {int(alpha_df.n_scored.iloc[0])}. Development data only.", "",
         "### Ridge alpha (frozen model, validation MAE)", "",
         _md(alpha_df.sort_values("alpha").assign(val_mae=lambda d: d.val_mae.round(3))), "",
         f"Selected alpha = {params['alpha']:g}. CUSUM scales at the initial fit: ridge {params['dev_scale']['ridge']:.2f}, "
         f"state-space {params['dev_scale']['ss']:.2f} (sensor units).", ""]
    for mdl, pre in MODELS.items():
        g = grid_df[grid_df.model == mdl].copy()
        g["selected"] = np.where((g.policy == f"{pre}cusum") & (g.k == params[f"{pre}k"]) & (g.h == params[f"{pre}h"]), "yes", "")
        g = g.sort_values(["val_mae", "n_refits"])[["policy", "k", "h", "val_mae", "n_refits", "n_alarms", "selected"]]
        g["val_mae"] = g.val_mae.round(3)
        L += [f"### {MODEL_TITLE[mdl]}: validation MAE by policy and CUSUM setting", "", _md(g), "",
              f"Selected CUSUM: k = {params[f'{pre}k']:g}, h = {params[f'{pre}h']:g}.", ""]
    refs = grid_df[grid_df.model == "ref"][["policy", "val_mae"]].assign(val_mae=lambda d: d.val_mae.round(3))
    L += ["### Naive references (validation MAE)", "", _md(refs), ""]
    (out / "tables_dev.md").write_text("\n".join(L))
    return params


# --------------------------------------------------------------------------- test run
def run_test(y, y_feat, params):
    _, (start, end) = spans(len(y))
    budget = budget_for(start, end)
    scale = {m: initial_scale(m, y, y_feat, start, params["alpha"]) for m in MODELS}
    results = {p: run_policy(p, y, y_feat, start, end, params, scale, budget) for p in POLICIES}
    ref = results["frozen"]
    for r in results.values():                                   # identical origins and targets for every policy
        assert np.array_equal(r.targets, ref.targets) and np.array_equal(r.origins, r.targets - 1)
        assert np.array_equal(np.isnan(r.residuals), np.isnan(ref.residuals))
    return results, scale, budget, (start, end)


def summarize_test(results, index, start, end, n_boot: int = 10_000):
    A = {p: np.abs(r.residuals) for p, r in results.items()}
    n = len(next(iter(A.values())))
    blk = C.AQ_BLOCK_HOURS
    nm = lambda a, idx: np.nanmean(a[idx], axis=1)
    rows = []
    for p, r in results.items():
        m = float(np.nanmean(A[p]))
        lo, hi = block_bootstrap(lambda idx: nm(A[p], idx), n, blk, n_boot)
        row = dict(policy=p, label=label(p), n_scored=int(np.sum(~np.isnan(A[p]))), mae=m, mae_lo=lo, mae_hi=hi,
                   n_refits=r.n_refits, n_alarms=r.policy_summary.get("n_alarms", np.nan),
                   n_alarms_suppressed=r.policy_summary.get("n_alarms_suppressed", np.nan),
                   refit_times=";".join(f"{index[t]:%Y-%m-%d %H:%M}" for t in r.refit_times))
        for ref in REFS:
            sk = 1.0 - m / float(np.nanmean(A[ref]))
            slo, shi = block_bootstrap(lambda idx: 1.0 - nm(A[p], idx) / nm(A[ref], idx), n, blk, n_boot)
            row.update({f"skill_vs_{ref}": sk, f"skill_vs_{ref}_lo": slo, f"skill_vs_{ref}_hi": shi})
        rows.append(row)
    summary = pd.DataFrame(rows)

    week = (np.arange(n)) // C.AQ_PERIODIC_EVERY
    full = [w for w in np.unique(week) if np.sum(week == w) == C.AQ_PERIODIC_EVERY]
    weekly = pd.DataFrame([dict(week=int(w), start=f"{index[start + np.where(week == w)[0][0]]:%Y-%m-%d %H:%M}",
                                n_scored=int(np.sum(~np.isnan(A['frozen'][week == w]))),
                                **{p: float(np.nanmean(A[p][week == w])) for p in results}) for w in np.unique(week)])
    paired = []
    for p, q, text in KEY_PAIRS:
        d = A[p] - A[q]
        lo, hi = block_bootstrap(lambda idx: nm(d, idx), n, blk, n_boot)
        wk = weekly[weekly.week.isin(full)]
        paired.append(dict(comparison=text, policy=p, reference=q, mean_diff=float(np.nanmean(d)), lo=lo, hi=hi,
                           share_hours_better=float(np.nanmean(np.where(np.isnan(d), np.nan, d < 0))),
                           weeks_better=int(np.sum(wk[p] < wk[q])), n_full_weeks=len(wk)))
    return summary, pd.DataFrame(paired), weekly


def write_test(results, scale, budget, span, params, index, y, out: Path, n_boot: int):
    start, end = span
    summary, paired, weekly = summarize_test(results, index, start, end, n_boot)
    pred = pd.DataFrame({"timestamp": index[start: end + 1], "hour_index": np.arange(start, end + 1),
                         "y": y[start: end + 1]})
    for p, r in results.items():
        pred[f"pred_{p}"] = r.y_pred
    pred.to_csv(out / "test_predictions.csv", index=False)
    summary.to_csv(out / "test_summary.csv", index=False)
    paired.to_csv(out / "test_paired.csv", index=False)
    weekly.to_csv(out / "test_weekly.csv", index=False)
    fig_rolling(results, index, start, end,
                f"Air Quality reserved test period ({index[start]:%Y-%m-%d} to {index[end]:%Y-%m-%d}): {C.AQ_ROLLING_HOURS}-h "
                "rolling MAE; CUSUM refit times mark suspected changes, not known ones", out / "figures" / "fig_aq_test_rolling")
    f3 = lambda v: f"{v:.3f}"
    s = summary.copy()
    tab = pd.DataFrame({"Model · policy": s.label, "Refits": s.n_refits.astype(int),
                        "MAE [95% block-bootstrap CI]": [f"{m:.1f} [{lo:.1f}, {hi:.1f}]" for m, lo, hi in zip(s.mae, s.mae_lo, s.mae_hi)],
                        "Skill vs persistence": [f"{f3(v)} [{f3(a)}, {f3(b)}]" for v, a, b in zip(s.skill_vs_persistence, s.skill_vs_persistence_lo, s.skill_vs_persistence_hi)],
                        "Skill vs seasonal naive": [f"{f3(v)} [{f3(a)}, {f3(b)}]" for v, a, b in zip(s.skill_vs_seasonal_naive, s.skill_vs_seasonal_naive_lo, s.skill_vs_seasonal_naive_hi)]})
    ptab = pd.DataFrame({"Comparison (first minus second)": paired.comparison,
                         "Mean |error| difference [95% CI]": [f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for m, lo, hi in zip(paired.mean_diff, paired.lo, paired.hi)],
                         "Full weeks better": [f"{a}/{b}" for a, b in zip(paired.weeks_better, paired.n_full_weeks)]})
    L = [f"## Air Quality reserved test period (hours {start}-{end}, {index[start]} to {index[end]})", "",
         f"Run once with the frozen development parameters (alpha {params['alpha']:g}; ridge CUSUM k {params['k']:g}, h {params['h']:g}; "
         f"state-space CUSUM k {params['ss_k']:g}, h {params['ss_h']:g}). Refit budget {budget} (weekly periodic). CUSUM scales at the "
         f"test initial fit: ridge {scale['ridge']:.2f}, state-space {scale['ss']:.2f}. Scored targets: {int(summary.n_scored.iloc[0])} "
         f"of {end - start + 1} hours (missing targets are not scored). MAE in {TARGET} sensor units. Intervals: circular "
         f"moving-block bootstrap, {C.AQ_BLOCK_HOURS}-h blocks, {n_boot} resamples. Skill = 1 - MAE / reference MAE (Ch. 7).", "",
         "### MAE, refits and skill", "", _md(tab), "",
         "### Paired differences on the same test hours (negative = first is better)", "", _md(ptab), "",
         "CUSUM refit times (suspected changes): " + "; ".join(f"{label(p)}: {summary.set_index('policy').loc[p, 'refit_times'] or 'none'}"
                                                              for p in ("cusum", "ss_cusum")), ""]
    (out / "tables_test.md").write_text("\n".join(L))
    return summary, paired


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("develop", help="validation rehearsal and parameter selection (no test hour is read)")
    d.add_argument("--out", default="results/air_quality")
    t = sub.add_parser("test", help="run the reserved test period once with the frozen parameters")
    t.add_argument("--out", default="results/air_quality")
    t.add_argument("--confirm-frozen", action="store_true", help="required: confirms the design is frozen")
    t.add_argument("--rerun-reason", default=None, help="required to rerun the test with changed parameters (logged)")
    t.add_argument("--n-boot", type=int, default=10_000)
    args = p.parse_args(argv)
    out = Path(args.out)

    if args.cmd == "develop":
        y, yf, idx = load_series()
        params, alpha_df, grid_df = develop(y, yf)
        params = write_develop(params, alpha_df, grid_df, y, yf, idx, out)
        print(f"selected: alpha {params['alpha']:g}; ridge CUSUM k {params['k']:g} h {params['h']:g}; "
              f"state-space CUSUM k {params['ss_k']:g} h {params['ss_h']:g}; wrote {out / 'aq_selected_params.json'}")
        print((out / "tables_dev.md").read_text())
        return

    if not args.confirm_frozen:
        raise SystemExit("The test period is run once, after the design is frozen. Re-run with --confirm-frozen.")
    params_path = out / "aq_selected_params.json"
    if not params_path.exists():
        raise SystemExit(f"{params_path} not found: run `develop` first.")
    params = json.loads(params_path.read_text())
    fp = params_fingerprint(params)
    marker = out / "test_run.json"
    log = json.loads(marker.read_text()) if marker.exists() else {"runs": []}
    if log["runs"] and log["runs"][0]["params_fingerprint"] != fp and not args.rerun_reason:
        raise SystemExit("The test period was already run with different parameters. Changing the design after seeing "
                         "test results turns the test into validation; pass --rerun-reason to proceed (it is logged).")
    y, yf, idx = load_series()
    results, scale, budget, span = run_test(y, yf, params)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    write_test(results, scale, budget, span, params, idx, y, out, args.n_boot)
    reason = args.rerun_reason or ("first run" if not log["runs"] else "reproduction with identical parameters")
    log["runs"].append(dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), params_fingerprint=fp,
                            reason=reason, versions=versions()))
    marker.write_text(json.dumps(log, indent=2))
    print((out / "tables_test.md").read_text())


if __name__ == "__main__":
    main(sys.argv[1:])
