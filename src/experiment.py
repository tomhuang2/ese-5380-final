"""Experiment driver.

Sub-commands::

    python -m src.experiment select-alpha --seeds dev --out results/dev
    python -m src.experiment select-cusum --seeds dev --params results/dev/selected_params.json --out results/dev
    python -m src.experiment run --seeds dev --conditions abrupt gradual none \
        --policies frozen periodic cusum persistence --params results/dev/selected_params.json --out results/dev
    python -m src.experiment timing-example --seed 0 --origin 1199

Final seeds (``config.FINAL_SEEDS``) are refused unless ``--allow-final`` is passed.  Selection
sub-commands refuse final seeds even with that flag, and a final run must take every tuned value
from the params file (no ``--k`` / ``--h`` overrides).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_backtest
from .detectors import TwoSidedCUSUM
from .features import design_rows, features_at_origin, lagged_design, trailing_window
from .metrics import (bootstrap_curve_ci, bootstrap_mean_ci, bootstrap_median_ci, mae, recovery_hours,
                      rolling_mae, segment_mae)
from .models import PersistenceForecaster, RidgeForecaster
from .policies import CUSUMPolicy, FrozenPolicy, PeriodicPolicy, periodic_refit_times
from .simulation import simulate
from .statespace import StateSpaceForecaster

# Policy names: "<policy>" uses the ridge baseline; "ss_<policy>" uses the state-space model.
MODEL_PREFIX = {"ridge": "", "ss": "ss_"}


# --------------------------------------------------------------------------- helpers
def parse_seeds(spec: str) -> list[int]:
    if spec == "dev":
        return list(C.DEV_SEEDS)
    if spec == "final":
        return list(C.FINAL_SEEDS)
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        elif part:
            seeds.append(int(part))
    return seeds


def guard_final(seeds, allow_final: bool) -> None:
    overlap = sorted(set(seeds) & set(C.FINAL_SEEDS))
    if overlap and not allow_final:
        raise SystemExit(f"Refusing to run reserved final seeds {overlap[:5]}... without --allow-final. "
                         "Final seeds are untouched until the design is frozen.")


def refuse_final_for_tuning(seeds) -> None:
    """Selection (tuning) never runs on final seeds, with or without --allow-final."""
    overlap = sorted(set(seeds) & set(C.FINAL_SEEDS))
    if overlap:
        raise SystemExit(f"Refusing to tune on reserved final seeds {overlap[:5]}...: "
                         "parameters are selected on development seeds only.")


def versions() -> dict:
    import matplotlib, sklearn
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                sklearn=sklearn.__version__, matplotlib=matplotlib.__version__)


def split_description() -> dict:
    return dict(train=[C.TRAIN_START, C.TRAIN_END], validation=[C.VAL_START, C.VAL_END],
                test=[C.TEST_START, C.TEST_END], change_index=C.CHANGE_INDEX,
                init_fit_targets=[C.TEST_START - C.WINDOW, C.TEST_START - 1], lags=list(C.LAGS),
                window=C.WINDOW, periodic_every=C.PERIODIC_EVERY,
                periodic_refit_times=periodic_refit_times(C.TEST_START, C.TEST_END, C.PERIODIC_EVERY),
                post_change_window=[C.CHANGE_INDEX, C.CHANGE_INDEX + C.POST_CHANGE_HOURS - 1],
                rolling_hours=C.ROLLING_HOURS, indexing="0-based hour index")


# --------------------------------------------------------------------------- alpha selection
def select_alpha(seeds, alphas, out_dir: Path) -> dict:
    """Choose the ridge penalty on development seeds using the chronological validation segment.

    Criterion: mean one-step MAE over validation targets [VAL_START, VAL_END] of a ridge model
    fitted once on the initial training segment (targets max(LAGS) .. TRAIN_END).  Ties go to
    the smallest alpha.  The validation segment precedes the regime change in every condition,
    so condition "none" is used.  Also records the pooled validation residual SD at the chosen
    alpha (the CUSUM residual scale for pass 2) and the per-seed validation MAE.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, resid_by_alpha = [], {a: [] for a in alphas}
    for seed in seeds:
        y = simulate(seed, "none").y
        X_tr, Y_tr = design_rows(y, max(C.LAGS), C.TRAIN_END)
        X_va, Y_va = design_rows(y, C.VAL_START, C.VAL_END)
        for alpha in alphas:
            m = RidgeForecaster(alpha).fit(X_tr, Y_tr)
            res = Y_va - m.predict(X_va)
            resid_by_alpha[alpha].append(res)
            rows.append(dict(seed=seed, alpha=alpha, val_mae=mae(res), val_resid_sd=float(np.std(res, ddof=1)),
                             n_train=len(Y_tr), n_val=len(Y_va),
                             intercept=m.intercept_, **{f"coef_lag{l}": c for l, c in zip(C.LAGS, m.coef_)}))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "alpha_selection_per_seed.csv", index=False)
    summ = []
    for alpha in alphas:
        vals = df.loc[df.alpha == alpha, "val_mae"].to_numpy()
        mean, lo, hi = bootstrap_mean_ci(vals)
        summ.append(dict(alpha=alpha, val_mae_mean=mean, ci_low=lo, ci_high=hi, n_seeds=len(vals)))
    summ_df = pd.DataFrame(summ).sort_values(["val_mae_mean", "alpha"]).reset_index(drop=True)
    summ_df.to_csv(out_dir / "alpha_selection_summary.csv", index=False)
    best_alpha = float(summ_df.iloc[0].alpha)
    pooled = np.concatenate(resid_by_alpha[best_alpha])
    per_seed_val_mae = df.loc[df.alpha == best_alpha, "val_mae"].to_numpy()
    params = dict(alpha=best_alpha, sigma_val=float(np.std(pooled, ddof=1)),
                  val_mae_mean=float(per_seed_val_mae.mean()),
                  val_mae_per_seed={int(s): float(v) for s, v in zip(df.loc[df.alpha == best_alpha, "seed"], per_seed_val_mae)},
                  criterion="mean validation MAE over development seeds; model fit on targets "
                            f"{max(C.LAGS)}..{C.TRAIN_END}, scored on targets {C.VAL_START}..{C.VAL_END}; ties -> smallest alpha",
                  alpha_grid=list(alphas), seeds=list(map(int, seeds)),
                  created=datetime.now(timezone.utc).isoformat(timespec="seconds"), versions=versions())
    (out_dir / "selected_params.json").write_text(json.dumps(params, indent=2))
    print(summ_df.to_string(index=False))
    print(f"\nselected alpha = {best_alpha}; pooled validation residual SD = {params['sigma_val']:.4f}")
    return params


# --------------------------------------------------------------------------- state-space residual scale
def ss_scale(seeds, params: dict, out_dir: Path) -> dict:
    """Residual scale of the state-space model on the chronological validation segment (development seeds).

    Mirrors the ridge ``sigma_val``: fit once on targets max(LAGS)..TRAIN_END, then forecast every
    validation target VAL_START..VAL_END one hour ahead with parameters fixed and the level state
    updated after each observation.  The pooled SD of these one-step residuals is the CUSUM scale
    for the state-space policies.  The model has no tuned hyperparameter (lam is estimated by
    maximum likelihood at every fit), so nothing else is selected here.
    """
    refuse_final_for_tuning(seeds)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, pooled = [], []
    for seed in seeds:
        y = simulate(seed, "none").y               # validation precedes the change in every condition
        X_tr, Y_tr = design_rows(y, max(C.LAGS), C.TRAIN_END)
        X_va, Y_va = design_rows(y, C.VAL_START, C.VAL_END)
        m = StateSpaceForecaster().fit(X_tr, Y_tr)
        lam_fit = m.lam
        res = np.empty(len(Y_va))
        for i, (x, yv) in enumerate(zip(X_va, Y_va)):
            res[i] = yv - m.predict_one(x)
            m.update(x, yv)
        pooled.append(res)
        rows.append(dict(seed=seed, lam=lam_fit, val_mae=mae(res), val_resid_sd=float(np.std(res, ddof=1))))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ss_scale_per_seed.csv", index=False)
    params = dict(params)
    params.update(ss_sigma_val=float(np.std(np.concatenate(pooled), ddof=1)), ss_val_mae_mean=float(df.val_mae.mean()),
                  ss_scale_note="pooled SD of state-space one-step validation residuals (fit on targets "
                                f"{max(C.LAGS)}..{C.TRAIN_END}, state updated through {C.VAL_START}..{C.VAL_END})")
    (out_dir / "selected_params.json").write_text(json.dumps(params, indent=2))
    print(df.lam.value_counts().sort_index().rename("seeds per fitted lam").to_string())
    print(f"\nstate-space validation MAE {params['ss_val_mae_mean']:.4f}; ss_sigma_val = {params['ss_sigma_val']:.4f}")
    return params


# --------------------------------------------------------------------------- CUSUM selection
CUSUM_CRITERION = ("grand mean of per-seed overall test MAE (targets {t0}..{t1}) over development seeds, "
                   "equal weight on the abrupt, gradual and no-shift conditions; ties -> fewer mean refits, "
                   "then larger h. The change hour and mu are not used by the criterion.")


def _forecaster_factory(model: str, params: dict):
    if model == "ridge":
        return lambda: RidgeForecaster(params["alpha"])
    if model == "ss":
        return lambda: StateSpaceForecaster()
    raise ValueError(f"unknown model {model!r}")


def select_cusum(seeds, k_grid, h_grid, params: dict, out_dir: Path, conditions=C.CONDITIONS,
                 model: str = "ridge") -> dict:
    """Choose the CUSUM reference value ``k`` and threshold ``h`` on development seeds.

    Criterion (fixed before any CUSUM result was computed): mean over conditions of the mean over
    seeds of overall one-step test MAE.  Overall MAE does not depend on where the change is, and the
    no-shift condition makes false alarms count against a setting.  The residual scale is the
    validation-only ``params['sigma_val']``; the refit budget equals the periodic policy's 9 refits.

    Leakage notes: every backtest is the same causal event loop used for evaluation; the detector
    sees only realised residuals; final seeds are refused.  The dev-seed CUSUM results are therefore
    *in-sample for this selection* (optimistic); the unbiased comparison is the final-seed run.
    Post-change MAE, pre-change refits and the periodic row are recorded as diagnostics only.
    """
    refuse_final_for_tuning(seeds)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre = MODEL_PREFIX[model]
    make_fc = _forecaster_factory(model, params)
    scale = params[f"{pre}sigma_val"]
    budget = len(periodic_refit_times(C.TEST_START, C.TEST_END, C.PERIODIC_EVERY))
    post = (C.CHANGE_INDEX, C.CHANGE_INDEX + C.POST_CHANGE_HOURS - 1)
    rows = []
    for seed in seeds:
        for cond in conditions:
            y = simulate(seed, cond).y
            configs = [(f"{pre}periodic", np.nan, np.nan)] + [(f"{pre}cusum", k, h) for k in k_grid for h in h_grid]
            for pol_name, k, h in configs:
                if pol_name.endswith("periodic"):
                    pol = PeriodicPolicy(C.PERIODIC_EVERY, C.TEST_START)
                else:
                    pol = CUSUMPolicy(TwoSidedCUSUM(k, h, scale), budget)
                r = run_backtest(y, make_fc(), pol, seed=seed, condition=cond)
                rt = np.asarray(r.refit_times, dtype=int)
                rows.append(dict(seed=seed, condition=cond, policy=pol_name, k=k, h=h,
                                 overall_mae=mae(r.residuals),
                                 post_change_mae=segment_mae(r.targets, r.residuals, *post)[0],
                                 n_refits=r.n_refits, n_refits_pre_change=int(np.sum(rt < C.CHANGE_INDEX)),
                                 hit_budget=bool(r.n_refits >= budget),
                                 n_alarms=r.policy_summary.get("n_alarms", np.nan)))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{pre}cusum_selection_per_seed.csv", index=False)

    summ = []
    for (pol_name, k, h), g in df.groupby(["policy", "k", "h"], dropna=False, sort=False):
        by_cond = g.groupby("condition")
        rec = dict(policy=pol_name, k=k, h=h,
                   criterion=float(by_cond.overall_mae.mean().loc[list(conditions)].mean()),
                   mean_refits=float(g.n_refits.mean()))
        for cond in conditions:
            gc = g[g.condition == cond]
            rec[f"overall_mae_{cond}"] = float(gc.overall_mae.mean())
            rec[f"post_change_mae_{cond}"] = float(gc.post_change_mae.mean())
            rec[f"refits_{cond}"] = float(gc.n_refits.mean())
            rec[f"refits_pre_change_{cond}"] = float(gc.n_refits_pre_change.mean())
            rec[f"share_hit_budget_{cond}"] = float(gc.hit_budget.mean())
        summ.append(rec)
    summ_df = pd.DataFrame(summ)
    cus = summ_df[summ_df.policy == f"{pre}cusum"].assign(neg_h=lambda d: -d.h)
    cus = cus.sort_values(["criterion", "mean_refits", "neg_h"]).drop(columns="neg_h")
    best = cus.iloc[0]
    summ_df = pd.concat([cus, summ_df[summ_df.policy == f"{pre}periodic"]], ignore_index=True)
    summ_df.insert(3, "rank", list(range(1, len(cus) + 1)) + [np.nan])
    summ_df.to_csv(out_dir / f"{pre}cusum_selection_summary.csv", index=False)

    params = dict(params)
    params.update({f"{pre}k": float(best.k), f"{pre}h": float(best.h), f"{pre}cusum_budget": budget,
                   f"{pre}cusum_criterion": CUSUM_CRITERION.format(t0=C.TEST_START, t1=C.TEST_END),
                   f"{pre}cusum_k_grid": list(map(float, k_grid)), f"{pre}cusum_h_grid": list(map(float, h_grid)),
                   f"{pre}cusum_seeds": list(map(int, seeds)), f"{pre}cusum_conditions": list(conditions),
                   f"{pre}cusum_selected": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    (out_dir / "selected_params.json").write_text(json.dumps(params, indent=2))
    show = summ_df[["policy", "k", "h", "rank", "criterion", "mean_refits"]
                   + [f"overall_mae_{c}" for c in conditions] + [f"refits_pre_change_{c}" for c in conditions]]
    print(show.round(4).to_string(index=False))
    print(f"\n[{model}] selected k = {best.k:g}, h = {best.h:g} (criterion {best.criterion:.4f})")
    return params


# --------------------------------------------------------------------------- policies
def build(policy_name: str, params: dict):
    budget = len(periodic_refit_times(C.TEST_START, C.TEST_END, C.PERIODIC_EVERY))
    alpha = params["alpha"]
    if policy_name == "frozen":
        return RidgeForecaster(alpha), FrozenPolicy()
    if policy_name == "periodic":
        return RidgeForecaster(alpha), PeriodicPolicy(C.PERIODIC_EVERY, C.TEST_START)
    if policy_name == "cusum":
        if "k" not in params or "h" not in params:
            raise SystemExit("CUSUM k and h are not in the params file; run `select-cusum` on development seeds first.")
        det = TwoSidedCUSUM(params["k"], params["h"], params["sigma_val"])
        return RidgeForecaster(alpha), CUSUMPolicy(det, budget)
    if policy_name == "ss_frozen":
        pol = FrozenPolicy(); pol.name = policy_name
        return StateSpaceForecaster(), pol
    if policy_name == "ss_periodic":
        pol = PeriodicPolicy(C.PERIODIC_EVERY, C.TEST_START); pol.name = policy_name
        return StateSpaceForecaster(), pol
    if policy_name == "ss_cusum":
        if not all(key in params for key in ("ss_k", "ss_h", "ss_sigma_val")):
            raise SystemExit("ss_k/ss_h/ss_sigma_val missing; run `ss-scale` and `select-cusum --model ss` first.")
        pol = CUSUMPolicy(TwoSidedCUSUM(params["ss_k"], params["ss_h"], params["ss_sigma_val"]), budget)
        pol.name = policy_name
        return StateSpaceForecaster(), pol
    if policy_name == "persistence":
        fc = PersistenceForecaster()
        pol = FrozenPolicy()
        pol.name = "persistence"
        return fc, pol
    raise ValueError(f"unknown policy {policy_name!r}")


# --------------------------------------------------------------------------- main experiment
def run_experiment(seeds, conditions, policies, params: dict, out_dir: Path,
                   n_boot: int = 10_000, n_boot_curve: int = 2_000, example_seed: int | None = None) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    example_seed = seeds[0] if example_seed is None else example_seed   # declared before any result is seen
    rows, refit_rows, curves, example = [], [], {}, {}
    post_first, post_last = C.CHANGE_INDEX, C.CHANGE_INDEX + C.POST_CHANGE_HOURS - 1
    pre_first, pre_last = C.TEST_START, C.CHANGE_INDEX - 1
    for seed in seeds:
        for cond in conditions:
            sim = simulate(seed, cond)
            results = {}
            for pol_name in policies:
                fc, pol = build(pol_name, params)
                results[pol_name] = run_backtest(sim.y, fc, pol, seed=seed, condition=cond)
            ref = next(iter(results.values()))
            for r in results.values():                      # identical origins/targets for every policy
                assert np.array_equal(r.targets, ref.targets) and np.array_equal(r.y_true, ref.y_true)
                assert np.array_equal(r.origins, r.targets - 1)
            for pol_name, r in results.items():
                overall = mae(r.residuals)
                pre, n_pre = segment_mae(r.targets, r.residuals, pre_first, pre_last)
                post, n_post = segment_mae(r.targets, r.residuals, post_first, post_last)
                roll = rolling_mae(r.residuals, C.ROLLING_HOURS)
                rt = np.asarray(r.refit_times, dtype=int)
                after = rt[rt >= C.CHANGE_INDEX]
                # Evaluation-only diagnostics: the change hour is used here to *describe* refits, never by a policy.
                diag = dict(n_refits_pre_change=int(np.sum(rt < C.CHANGE_INDEX)),
                            first_refit_after_change=float(after[0] - C.CHANGE_INDEX) if len(after) else np.nan)
                for tag, factor in C.RECOVERY_FACTORS.items():
                    if cond in C.RECOVERY_CONDITIONS:
                        rec = recovery_hours(roll, r.targets, C.CHANGE_INDEX, params["val_mae_mean"],
                                             factor, C.RECOVERY_CONSECUTIVE, C.ROLLING_HOURS)
                        diag[f"recovery_status{tag}"] = "censored" if rec is None else "recovered"
                        diag[f"recovery_hours{tag}"] = np.nan if rec is None else float(rec)
                    else:
                        diag[f"recovery_status{tag}"], diag[f"recovery_hours{tag}"] = "n/a", np.nan
                rows.append(dict(seed=seed, condition=cond, policy=pol_name, overall_mae=overall,
                                 pre_change_mae=pre, post_change_mae=post, n_refits=r.n_refits,
                                 n_scored=len(r.targets), n_pre=n_pre, n_post=n_post, **diag,
                                 refit_times=";".join(map(str, r.refit_times)), **r.policy_summary))
                for t_refit in r.refit_times:
                    refit_rows.append(dict(seed=seed, condition=cond, policy=pol_name, refit_time=t_refit))
                curves.setdefault((cond, pol_name), []).append(roll)
                if seed == example_seed:
                    example.setdefault(cond, {})[pol_name] = r
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_seed_metrics.csv", index=False)
    pd.DataFrame(refit_rows, columns=["seed", "condition", "policy", "refit_time"]).to_csv(out_dir / "refit_times.csv", index=False)

    # Seed-level summaries (independent simulation runs are the uncertainty unit).
    summ = []
    for cond in conditions:
        for pol_name in policies:
            sub = df[(df.condition == cond) & (df.policy == pol_name)]
            for metric in ("overall_mae", "pre_change_mae", "post_change_mae", "n_refits"):
                vals = sub[metric].to_numpy(dtype=float)
                mean, lo, hi = bootstrap_mean_ci(vals, n_boot=n_boot)
                summ.append(dict(condition=cond, policy=pol_name, metric=metric, n_seeds=len(vals), mean=mean,
                                 ci_low=lo, ci_high=hi, sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                 n_scored_total=int(sub["n_scored"].sum()) if metric == "overall_mae" else
                                 int(sub["n_post"].sum()) if metric == "post_change_mae" else
                                 int(sub["n_pre"].sum()) if metric == "pre_change_mae" else len(vals)))
    pd.DataFrame(summ).to_csv(out_dir / "summary.csv", index=False)

    # Paired differences against each reference policy present (common random numbers: same seeds).
    paired, rec_paired = [], []
    for reference in [p for p in ("frozen", "periodic", "cusum", "ss_frozen", "ss_periodic") if p in policies]:
        for cond in conditions:
            base = df[(df.condition == cond) & (df.policy == reference)].set_index("seed")
            for pol_name in policies:
                if pol_name == reference:
                    continue
                other = df[(df.condition == cond) & (df.policy == pol_name)].set_index("seed").loc[base.index]
                for metric in ("overall_mae", "pre_change_mae", "post_change_mae"):
                    d = (other[metric] - base[metric]).to_numpy(dtype=float)
                    mean, lo, hi = bootstrap_mean_ci(d, n_boot=n_boot)
                    paired.append(dict(condition=cond, policy=pol_name, reference=reference, metric=metric,
                                       mean_diff=mean, ci_low=lo, ci_high=hi, n_seeds=len(d),
                                       share_seeds_better=float(np.mean(d < 0)), share_seeds_tied=float(np.mean(d == 0))))
                if cond in C.RECOVERY_CONDITIONS:                       # censored runs count as +inf
                    for tag, factor in C.RECOVERY_FACTORS.items():
                        a = np.where(other[f"recovery_status{tag}"] == "recovered", other[f"recovery_hours{tag}"], np.inf)
                        b = np.where(base[f"recovery_status{tag}"] == "recovered", base[f"recovery_hours{tag}"], np.inf)
                        rec_paired.append(dict(condition=cond, policy=pol_name, reference=reference, factor=factor,
                                               n_seeds=len(a), n_earlier=int(np.sum(a < b)), n_tied=int(np.sum(a == b)),
                                               n_later=int(np.sum(a > b))))
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(out_dir / "paired_differences.csv", index=False)
    if len(paired_df):                                                  # pass-1 file name, kept for compatibility
        paired_df[paired_df.reference == "frozen"].to_csv(out_dir / "paired_differences_vs_frozen.csv", index=False)

    # Recovery after the abrupt change (seed is the unit; censored runs = +inf, so the median is robust to them).
    rec_rows = []
    for tag, factor in C.RECOVERY_FACTORS.items():
        for cond in [c for c in conditions if c in C.RECOVERY_CONDITIONS]:
            for pol_name in policies:
                sub = df[(df.condition == cond) & (df.policy == pol_name)]
                v = np.where(sub[f"recovery_status{tag}"] == "recovered", sub[f"recovery_hours{tag}"], np.inf)
                med, lo, hi = bootstrap_median_ci(v, n_boot=n_boot)
                rec_rows.append(dict(condition=cond, policy=pol_name, factor=factor, primary=(tag == ""),
                                     n_seeds=len(v), n_censored=int(np.isinf(v).sum()),
                                     median_hours=med, ci_low=lo, ci_high=hi, threshold=factor * params["val_mae_mean"]))
    pd.DataFrame(rec_rows).to_csv(out_dir / "recovery_summary.csv", index=False)
    pd.DataFrame(rec_paired).to_csv(out_dir / "recovery_paired.csv", index=False)

    # Rolling-MAE curves relative to the change hour.
    curve_rows = []
    targets = np.arange(C.TEST_START, C.TEST_END + 1)
    for (cond, pol_name), mats in curves.items():
        M = np.vstack(mats)
        mean, lo, hi = bootstrap_curve_ci(M, n_boot=n_boot_curve)
        for j, s in enumerate(targets):
            if np.isnan(mean[j]):
                continue
            curve_rows.append(dict(condition=cond, policy=pol_name, target=int(s), rel_hour=int(s - C.CHANGE_INDEX),
                                   mean=mean[j], ci_low=lo[j], ci_high=hi[j], n_seeds=M.shape[0]))
    pd.DataFrame(curve_rows).to_csv(out_dir / "rolling_mae_summary.csv", index=False)

    # Illustrative trajectory (first requested seed, fixed before running).
    ex_rows = []
    for cond, by_pol in example.items():
        sim = simulate(example_seed, cond)
        for pol_name, r in by_pol.items():
            for s, yp, e in zip(r.targets, r.y_pred, r.residuals):
                ex_rows.append(dict(seed=example_seed, condition=cond, policy=pol_name, target=int(s),
                                    y=sim.y[s], mu=sim.mu[s], y_pred=yp, residual=e))
    pd.DataFrame(ex_rows).to_csv(out_dir / "example_trajectory.csv", index=False)

    cfg = dict(seeds=list(map(int, seeds)), conditions=list(conditions), policies=list(policies),
               params={k: v for k, v in params.items() if k != "val_mae_per_seed"},
               splits=split_description(), n_boot=n_boot, n_boot_curve=n_boot_curve, example_seed=int(example_seed),
               final_seeds_touched=bool(set(seeds) & set(C.FINAL_SEEDS)),
               created=datetime.now(timezone.utc).isoformat(timespec="seconds"), versions=versions())
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    show = pd.DataFrame(summ)
    show = show[show.metric.isin(["overall_mae", "post_change_mae", "n_refits"])]
    print(show.pivot_table(index=["condition", "policy"], columns="metric", values="mean").round(4).to_string())
    print(f"\nwrote results to {out_dir}")
    return df


# --------------------------------------------------------------------------- hand-checked timing example
def timing_example(seed: int, origin: int, window: int = C.WINDOW, alpha: float = 0.01) -> str:
    """Print the exact observations behind one forecast and one refit, for the report."""
    sim = simulate(seed, "abrupt")
    y = sim.y
    t = origin
    feats = features_at_origin(y[: t + 1], t)
    row = lagged_design(y)[t + 1]
    init_end = C.TEST_START - 1
    model = RidgeForecaster(alpha).fit(*trailing_window(y[: init_end + 1], init_end, window))
    forecast = model.predict_one(feats)
    lines = [f"Hand-checked timing example (seed {seed}, condition abrupt, 0-based hours)",
             f"Forecast origin: end of hour t = {t}, after observing y[{t}] = {y[t]:+.4f}",
             f"Target: y[{t + 1}] = {y[t + 1]:+.4f} (realised one hour later; true mean mu[{t + 1}] = {sim.mu[t + 1]:.2f}, mu[{t}] = {sim.mu[t]:.2f})",
             "Features available at the origin:"]
    for lag, v in zip(C.LAGS, feats):
        lines.append(f"  lag {lag:>2}: y[{t + 1 - lag}] = {v:+.4f}")
    lines.append(f"Check: features_at_origin == lagged_design row {t + 1}: {np.array_equal(feats, row)}")
    lines.append(f"Shared initial model (fit on targets {init_end - window + 1}..{init_end}, alpha={alpha:g}): intercept {model.intercept_:+.4f}, "
                 + ", ".join(f"coef lag{l} {c:+.4f}" for l, c in zip(C.LAGS, model.coef_)))
    lines.append(f"Forecast issued at hour {t} for y[{t + 1}]: {forecast:+.4f}; scored after y[{t + 1}] is observed: "
                 f"residual e[{t + 1}] = y[{t + 1}] - forecast = {y[t + 1] - forecast:+.4f}")
    lines.append(f"Latest observation index used: {t + 1 - min(C.LAGS)} (= origin); earliest: {t + 1 - max(C.LAGS)}")
    X, Y = trailing_window(y[: t + 1], t, window)
    lines.append(f"If a refit happened at hour {t}: training targets {t - window + 1}..{t} ({len(Y)} rows); "
                 f"newest observation entering any feature = y[{t - 1}]; newest target = y[{t}]; "
                 f"y[{t + 1}] is NOT available (array cut at length {t + 1}).")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("select-alpha", help="choose ridge alpha on validation data (development seeds)")
    a.add_argument("--seeds", default="dev")
    a.add_argument("--alphas", type=float, nargs="+", default=list(C.ALPHA_GRID))
    a.add_argument("--out", default="results/dev")
    a.add_argument("--allow-final", action="store_true")

    q = sub.add_parser("ss-scale", help="state-space residual scale on validation data (development seeds)")
    q.add_argument("--seeds", default="dev")
    q.add_argument("--params", default="results/dev/selected_params.json")
    q.add_argument("--out", default="results/dev")

    s = sub.add_parser("select-cusum", help="choose CUSUM k and h on development seeds (never final seeds)")
    s.add_argument("--model", choices=sorted(MODEL_PREFIX), default="ridge")
    s.add_argument("--seeds", default="dev")
    s.add_argument("--k-grid", type=float, nargs="+", default=list(C.CUSUM_K_GRID))
    s.add_argument("--h-grid", type=float, nargs="+", default=list(C.CUSUM_H_GRID))
    s.add_argument("--params", default="results/dev/selected_params.json")
    s.add_argument("--out", default="results/dev")

    r = sub.add_parser("run", help="run the backtest experiment")
    r.add_argument("--seeds", default="dev")
    r.add_argument("--conditions", nargs="+", default=list(C.CONDITIONS))
    r.add_argument("--policies", nargs="+", default=["frozen", "periodic", "cusum", "persistence"])
    r.add_argument("--params", default="results/dev/selected_params.json")
    r.add_argument("--out", default="results/dev")
    r.add_argument("--n-boot", type=int, default=10_000)
    r.add_argument("--n-boot-curve", type=int, default=2_000)
    r.add_argument("--k", type=float, default=None, help="CUSUM reference value (overrides params file)")
    r.add_argument("--h", type=float, default=None, help="CUSUM threshold (overrides params file)")
    r.add_argument("--allow-final", action="store_true")

    e = sub.add_parser("timing-example", help="print one hand-checked input/target timing example")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--origin", type=int, default=1199)
    e.add_argument("--alpha", type=float, default=0.01)

    args = p.parse_args(argv)
    if args.cmd == "select-alpha":
        seeds = parse_seeds(args.seeds)
        refuse_final_for_tuning(seeds)
        select_alpha(seeds, tuple(args.alphas), Path(args.out))
    elif args.cmd == "ss-scale":
        seeds = parse_seeds(args.seeds)
        refuse_final_for_tuning(seeds)
        ss_scale(seeds, json.loads(Path(args.params).read_text()), Path(args.out))
    elif args.cmd == "select-cusum":
        seeds = parse_seeds(args.seeds)
        refuse_final_for_tuning(seeds)
        params = json.loads(Path(args.params).read_text())
        select_cusum(seeds, tuple(args.k_grid), tuple(args.h_grid), params, Path(args.out), model=args.model)
    elif args.cmd == "run":
        seeds = parse_seeds(args.seeds)
        guard_final(seeds, args.allow_final)
        uses_final = bool(set(seeds) & set(C.FINAL_SEEDS))
        if uses_final and (args.k is not None or args.h is not None):
            raise SystemExit("A final-seed run must use the frozen params file; --k/--h overrides are refused.")
        params = json.loads(Path(args.params).read_text())
        if args.k is not None:
            params["k"] = args.k
        if args.h is not None:
            params["h"] = args.h
        run_experiment(seeds, args.conditions, args.policies, params, Path(args.out),
                       n_boot=args.n_boot, n_boot_curve=args.n_boot_curve)
    elif args.cmd == "timing-example":
        print(timing_example(args.seed, args.origin, alpha=args.alpha))


if __name__ == "__main__":
    main(sys.argv[1:])
