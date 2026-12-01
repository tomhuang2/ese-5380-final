"""Paper figures sized for the NeurIPS text block (5.5 in wide), written to paper/figures/.

Usage: python scripts/make_paper_figures.py
Reads result files in results/final (simulation, test seeds) and results/dev (development seeds), and the
Air Quality training period (via src.data) for the autocorrelation figure.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.plots import AXIS, COLOR, GRID, INK, INK2, MUTED  # noqa: E402

OUT = Path("paper/figures")
OUT.mkdir(parents=True, exist_ok=True)
W = 5.5
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42,                                   # embed TrueType fonts (no Type 3) for the PDF checker
})
NAMES = {"frozen": "Frozen", "periodic": "Periodic", "cusum": "CUSUM", "persistence": "Naive"}
MODELS = [("ridge", "", "(a) Ridge AR"), ("ss", "ss_", "(b) State-space model")]


def _save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf")


def fig_sim(cond, name, xlim=(-100, 400), bin_hours=10):
    """Rolling MAE around the change (top) and when CUSUM refit, pooled over the seeds (bottom strip)."""
    curves = pd.read_csv("results/final/rolling_mae_summary.csv")
    sub = curves[(curves.condition == cond) & curves.rel_hour.between(*xlim)]
    refits = pd.read_csv("results/final/refit_times.csv")
    refits = refits[refits.condition == cond]
    n_seeds = refits.seed.nunique()
    fig, axes = plt.subplots(2, 2, figsize=(W, 2.6), sharex=True, sharey="row",
                             gridspec_kw=dict(height_ratios=[3.3, 1]))
    bins = np.arange(xlim[0], xlim[1] + bin_hours, bin_hours)
    for j, (mdl, pre, title) in enumerate(MODELS):
        ax, strip = axes[0, j], axes[1, j]
        for base in ("frozen", "periodic", "cusum", "persistence"):
            pol = base if base == "persistence" else f"{pre}{base}"
            d = sub[sub.policy == pol].sort_values("rel_hour")
            ref = base == "persistence"
            ax.fill_between(d.rel_hour, d.ci_low, d.ci_high, color=COLOR[base], alpha=0.07 if ref else 0.16, lw=0)
            ax.plot(d.rel_hour, d["mean"], color=COLOR[base], lw=0.9 if ref else 1.3,
                    label=NAMES[base] + (" (9 refits)" if base == "periodic" else ""))
        rel = refits[refits.policy == f"{pre}cusum"].refit_time - C.CHANGE_INDEX
        strip.hist(rel[(rel >= xlim[0]) & (rel <= xlim[1])], bins=bins, color=COLOR["cusum"], alpha=0.85, lw=0)
        for a_ in (ax, strip):
            for rt in range(C.TEST_START + C.PERIODIC_EVERY - 1, C.TEST_END, C.PERIODIC_EVERY):
                r = rt - C.CHANGE_INDEX
                if xlim[0] <= r <= xlim[1]:
                    a_.axvline(r, color=COLOR["periodic"], lw=0.9, alpha=0.75, ls=(0, (1.5, 1.5)), zorder=0.5)
            a_.axvline(0, color=INK2, lw=0.8)
            a_.grid(axis="x", visible=False)                 # refits fall on the 100-hour grid lines otherwise
        ax.set_title(title, loc="left")
        strip.set_xlim(*xlim)
        strip.set_xlabel("Hours since the change (hour 1200)")
    axes[0, 0].set_ylabel(f"{C.ROLLING_HOURS}-hour rolling MAE")
    axes[1, 0].set_ylabel(f"CUSUM refits\n({n_seeds} seeds)", fontsize=6.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.4)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.82, bottom=0.14, wspace=0.16, hspace=0.12)
    _save(fig, name)






def fig_design(name="fig_design"):
    """Schematic of the study design: chronological splits, the change, the initial fit and the periodic refits.

    Uses only constants from src/config.py (no result files). Air Quality dates assume the audited one-hour grid
    starting 2004-03-10 18:00 (no gaps or daylight-saving jumps), which places the test start at 2005-01-16 15:00.
    """
    from src.policies import periodic_refit_times
    aq_n = 9357
    aq_train_end, aq_val_end = C.aq_split_bounds(aq_n)
    aq_start = pd.Timestamp("2004-03-10 18:00")
    date = lambda i: (aq_start + pd.Timedelta(hours=int(i))).strftime("%-d %b %Y")
    fills = {"Training": GRID, "Validation": AXIS, "Test": MUTED}           # one neutral ramp: later = darker
    rows = [
        dict(ax_title="(a) Simulation: each seed is 2,000 hours", n=C.N_OBS,
             spans=[("Training", C.TRAIN_START, C.TRAIN_END), ("Validation", C.VAL_START, C.VAL_END),
                    ("Test", C.TEST_START, C.TEST_END)],
             test_label="Test", window=C.WINDOW, change=C.CHANGE_INDEX,
             refits=periodic_refit_times(C.TEST_START, C.TEST_END, C.PERIODIC_EVERY), every="every 100 h",
             ticks=[0, C.VAL_START, C.TEST_START, C.CHANGE_INDEX, C.N_OBS],
             ticklabels=["hour 0", "500", "1000", "1200", "2000"]),
        dict(ax_title="(b) UCI Air Quality: one series of 9,357 hours", n=aq_n,
             spans=[("Training", 0, aq_train_end), ("Validation", aq_train_end + 1, aq_val_end),
                    ("Test", aq_val_end + 1, aq_n - 1)],
             test_label="Test", window=C.AQ_WINDOW, change=None,
             refits=periodic_refit_times(aq_val_end + 1, aq_n - 1, C.AQ_PERIODIC_EVERY), every="weekly",
             ticks=[0, aq_train_end + 1, aq_val_end + 1, aq_n - 1],
             ticklabels=[date(0), date(aq_train_end + 1), date(aq_val_end + 1), date(aq_n - 1)]),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(W, 2.15))
    bar_h = 0.55
    for ax, r in zip(axes, rows):
        for label, a, b in r["spans"]:
            ax.broken_barh([(a, b - a + 1)], (0, bar_h), facecolor=fills[label], edgecolor="white", linewidth=1.5)
            text = r["test_label"] if label == "Test" else label
            ax.text((a + b + 1) / 2, bar_h / 2, text, ha="center", va="center", fontsize=7, color=INK)
        test_start = r["spans"][2][1]
        # initial fit shared by every policy: the sliding window just before the test (bracket above the bar)
        w0, y = test_start - r["window"], bar_h + 0.22
        ax.plot([w0, w0, test_start, test_start], [y - 0.08, y, y, y - 0.08], color=INK2, lw=0.8)
        ax.text((w0 + test_start) / 2, y + 0.07, f"initial fit: last {r['window']} h", ha="center", va="bottom",
                fontsize=6.5, color=INK2)
        # periodic refit ticks below the bar (CUSUM may refit at any hour, no more often in total)
        for t in r["refits"]:
            ax.plot([t, t], [-0.06, -0.3], color=COLOR["periodic"], lw=1.1, solid_capstyle="butt")
        ax.text(r["refits"][0] - 0.012 * r["n"], -0.18, f"periodic refits, {r['every']} ({len(r['refits'])})",
                ha="right", va="center", fontsize=6.5, color=INK2)
        if r["change"] is not None:
            ax.plot([r["change"]] * 2, [-0.04, bar_h + 0.42], color=INK, lw=0.9, ls=(0, (3, 2)))
            ax.text(r["change"] + 0.008 * r["n"], bar_h + 0.42, "change: abrupt, gradual or none", ha="left",
                    va="top", fontsize=6.5, color=INK)
        ax.set_xlim(-0.01 * r["n"], 1.01 * r["n"])
        ax.set_ylim(-0.42, bar_h + 0.62)
        ax.set_xticks(r["ticks"])
        ax.set_xticklabels(r["ticklabels"], fontsize=6.5)
        ax.tick_params(axis="x", length=2.5, pad=1.5)
        ax.set_yticks([])
        ax.grid(False)
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_position(("data", -0.42))
        ax.set_title(r["ax_title"], loc="left", fontsize=7.5, pad=2)
    fig.tight_layout(h_pad=0.6)
    _save(fig, name)


def fig_cusum(name="fig_cusum", seed=0, cond="abrupt", xlim=(-120, 180)):
    """How the CUSUM trigger works, on one development series (ridge AR, CUSUM policy).

    Rebuilds the detector path from the saved one-step errors and the frozen (k, h, s); the alarm hours are checked
    against results/dev/refit_times.csv, so the figure shows exactly what the backtest did.
    """
    import json
    params = json.loads(Path("results/dev/selected_params.json").read_text())
    k, h, s = params["k"], params["h"], params["sigma_val"]
    ex = pd.read_csv("results/dev/example_trajectory.csv")
    d = ex[(ex.seed == seed) & (ex.condition == cond) & (ex.policy == "cusum")].sort_values("target")
    hours, z = d.target.to_numpy(), d.residual.to_numpy() / s
    sp, sm, s_plus, s_minus, alarms = 0.0, 0.0, [], [], []
    for t, zt in zip(hours, z):
        sp, sm = max(0.0, sp + zt - k), max(0.0, sm - zt - k)
        s_plus.append(sp), s_minus.append(sm)
        if t < C.TEST_END and (sp > h or sm > h):                  # no decision after the last scored hour
            alarms.append(int(t))
            sp = sm = 0.0
    rt = pd.read_csv("results/dev/refit_times.csv")
    saved = rt[(rt.seed == seed) & (rt.condition == cond) & (rt.policy == "cusum")].refit_time.tolist()
    assert alarms[:len(saved)] == saved, (alarms, saved)
    rel = hours - C.CHANGE_INDEX
    keep = (rel >= xlim[0]) & (rel <= xlim[1])
    fig, axes = plt.subplots(2, 1, figsize=(W, 2.9), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.15]))
    ax = axes[0]
    ax.plot(rel[keep], z[keep], color=MUTED, lw=0.6, label="error $z_t$")
    zbar = pd.Series(z).rolling(24, min_periods=24).mean().to_numpy()        # trailing mean: past hours only
    ax.plot(rel[keep], zbar[keep], color=INK, lw=1.4, label="24-hour rolling mean of $z_t$")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axhline(k, color=COLOR["cusum"], lw=0.9, ls=(0, (1, 1.5)), label=f"allowance $k$ = {k:g}")
    ax.set_ylabel("Standardized\nerror $z_t$")
    ax.set_ylim(-3.2, 3.6)
    ax.set_title("(a) Standardized one-step errors $z_t$ of the ridge model", loc="left")
    ax = axes[1]
    ax.plot(rel[keep], np.array(s_plus)[keep], color=COLOR["cusum"], lw=1.3, label="$S^{+}$: forecasts too low")
    ax.plot(rel[keep], np.array(s_minus)[keep], color=MUTED, lw=1.0, label="$S^{-}$: forecasts too high")
    ax.axhline(h, color=INK2, lw=0.9, ls=(0, (4, 2)), label=f"threshold $h$ = {h:g}")
    ax.set_ylabel("Cumulative\nsum")
    ax.set_ylim(0, h * 1.3)
    ax.set_title("(b) CUSUM statistics: exceeding $h$ triggers a refit and restarts both at zero", loc="left")
    ax.set_xlabel("Hours since the change (hour 1200); development seed 0, abrupt shift")
    for a in axes:
        a.axvline(0, color=INK, lw=0.9, ls=(0, (3, 2)))
        for t in alarms:
            if xlim[0] <= t - C.CHANGE_INDEX <= xlim[1]:
                a.axvline(t - C.CHANGE_INDEX, color=COLOR["cusum"], lw=0.8, alpha=0.55)
    for t in alarms:
        r = t - C.CHANGE_INDEX
        if xlim[0] <= r <= xlim[1]:
            axes[1].text(r + 2, h * 1.06, "unneeded refit" if r < 0 else "refit", fontsize=6.5, color=INK2,
                         ha="left", va="bottom")
    axes[1].set_xlim(*xlim)
    handles, labels = [], []
    for a in axes:
        hh, ll = a.get_legend_handles_labels()
        handles += hh
        labels += ll
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), handlelength=1.8,
               columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.86), h_pad=0.4)
    _save(fig, name)


def fig_aq_acf(name="fig_aq_acf", max_lag=72):
    """ACF and PACF of the Air Quality target on the training segment (values before the validation period only).

    Missing hours are skipped: each lag uses the pairs where both values are observed. The PACF follows from the ACF
    by the Durbin-Levinson recursion."""
    from src.data import hourly_series, load_raw
    y = hourly_series(load_raw())
    tr_end, _ = C.aq_split_bounds(len(y))
    x = y.iloc[: tr_end + 1].to_numpy(dtype=float)
    x = x - np.nanmean(x)
    var = np.nanmean(x * x)
    acf = np.array([1.0] + [np.nanmean(x[:-k] * x[k:]) / var for k in range(1, max_lag + 1)])
    pacf = np.zeros(max_lag + 1); pacf[0] = 1.0
    phi = np.zeros(max_lag + 1)
    for k in range(1, max_lag + 1):                           # Durbin-Levinson
        a = (acf[k] - np.dot(phi[1:k], acf[k - 1:0:-1])) / (1.0 - np.dot(phi[1:k], acf[1:k]))
        new = phi.copy(); new[k] = a
        new[1:k] = phi[1:k] - a * phi[k - 1:0:-1]
        phi = new; pacf[k] = a
    band = 1.96 / np.sqrt(np.sum(~np.isnan(x)))
    used = {1, 2, 3, 24}
    lags = np.arange(1, max_lag + 1)
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75), sharey=True)
    for ax, vals, title in zip(axes, (acf, pacf), ("(a) Autocorrelation (ACF)", "(b) Partial autocorrelation (PACF)")):
        ax.axhspan(-band, band, color=GRID, alpha=0.8, lw=0)
        ax.axhline(0, color=AXIS, lw=0.6)
        for k in lags:
            c = INK if k in used else MUTED
            ax.vlines(k, 0, vals[k], color=c, lw=1.4 if k in used else 0.9)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Lag (hours)")
        ax.set_xticks([1, 12, 24, 36, 48, 60, 72])
        ax.set_xlim(0, max_lag + 1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(-0.4, 1.0)
    fig.tight_layout(w_pad=1.0)
    _save(fig, name)
    print("ACF lags 1,2,3,24,48:", np.round(acf[[1, 2, 3, 24, 48]], 3))
    print("PACF lags 1-4, 23-26, 48:", np.round(pacf[[1, 2, 3, 4, 23, 24, 25, 26, 48]], 3))
    big = [k for k in lags if abs(pacf[k]) > 0.1]
    print("PACF |value|>0.1 at lags:", big, "band", round(band, 3))


if __name__ == "__main__":
    fig_design()
    fig_cusum()
    fig_sim("abrupt", "fig_sim_abrupt")
    fig_aq_acf()
