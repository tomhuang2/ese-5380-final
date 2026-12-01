"""Data audit for the UCI Air Quality target series.

Usage: python scripts/air_quality_audit.py [results/air_quality]
Writes data_audit.txt and figures/fig_aq_series.{png,pdf} into the output folder.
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
from src.data import CSV_SHA256, TARGET, default_csv_path, hourly_series, load_raw, missing_runs  # noqa: E402
from src.plots import AXIS, INK2, MUTED  # noqa: E402  (shared style)

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/air_quality")
(out / "figures").mkdir(parents=True, exist_ok=True)

df = load_raw()
y = hourly_series(df)
n = len(y)
tr_end, va_end = C.aq_split_bounds(n)
segs = [("train", 0, tr_end), ("validation", tr_end + 1, va_end), ("test", va_end + 1, n - 1)]
runs = missing_runs(y.to_numpy())
spacing = df.index.to_series().diff().dropna().value_counts()
# Value-based statistics use the training segment only (validation also shown in the split table);
# for the reserved test segment only its length and missing count are reported, and its values are
# not plotted, so nothing about test-period behaviour can steer design choices.
train = y.iloc[: tr_end + 1]
v = train.to_numpy()
pairs = ~np.isnan(v[1:]) & ~np.isnan(v[:-1])
lag1 = np.corrcoef(v[1:][pairs], v[:-1][pairs])[0, 1]
pairs24 = ~np.isnan(v[24:]) & ~np.isnan(v[:-24])
lag24 = np.corrcoef(v[24:][pairs24], v[:-24][pairs24])[0, 1]
profile = train.groupby(train.index.hour).mean()

L = []
L.append("UCI Air Quality audit (dataset 360; De Vito et al., 2008; CC BY 4.0)")
L.append(f"File: {default_csv_path()}  SHA-256 {CSV_SHA256} (verified on load)")
L.append(f"Rows with a timestamp: {len(df)}; columns: {', '.join(df.columns)}")
L.append(f"Time range: {df.index.min()} -> {df.index.max()}")
L.append(f"Spacing between consecutive rows: {', '.join(f'{k} x{v_}' for k, v_ in spacing.items())}; duplicate timestamps: "
         f"{int(df.index.duplicated().sum())}; hours absent from the file: {n - len(df)}")
L.append("Daylight saving: 2004-03-28, 2004-10-31 and 2005-03-27 each have 24 rows, so timestamps follow a fixed clock "
         "(no DST jumps).  The time zone is not documented: ASSUMPTION local standard time.")
L.append("UCI page states 9358 instances recorded March 2004 - February 2005; the file has 9357 rows through 2005-04-04 "
         "(documentation discrepancy; the file is used as is).")
L.append("Aggregation: hourly averages (documented).  Whether a row's timestamp marks the start or end of its hour is not "
         "documented: ASSUMPTION the value is available at the end of the labelled hour; forecasts are 1 h ahead.")
L.append("Missing values coded -200 (documented) -> NaN.  NaN count per column: "
         + ", ".join(f"{c} {int(k)}" for c, k in df.isna().sum().items()))
L.append("")
L.append(f"Target: {TARGET} (tin-oxide sensor hourly averaged response; a sensor response, NOT a CO concentration).")
L.append(f"  observed {int(y.notna().sum())} / {n} hours; missing {int(y.isna().sum())} in {len(runs)} runs; run lengths: "
         + ", ".join(f"{int(l)} h x{int(c)}" for l, c in runs.length.value_counts().sort_index().items()))
for _, r in runs.sort_values("length", ascending=False).head(5).iterrows():
    L.append(f"  gap of {int(r.length)} h: {y.index[int(r.start)]} -> {y.index[int(r.end)]} (index {int(r.start)}-{int(r.end)})")
L.append(f"  lag-1 autocorrelation {lag1:.3f}; lag-24 autocorrelation {lag24:.3f} (observed pairs, training segment only)")
L.append(f"  training-period mean by hour of day: min {profile.min():.0f} (hour {profile.idxmin()}), "
         f"max {profile.max():.0f} (hour {profile.idxmax()})")
L.append("")
L.append("Chronological split (0-based index into the hourly grid; 60/20/20):")
for name, a, b in segs:
    s = y.iloc[a: b + 1]
    stats = (f"  mean {s.mean():.0f}  SD {s.std():.0f}  min {s.min():.0f}  max {s.max():.0f}" if name != "test"
             else "  (values reserved: not summarised)")
    L.append(f"  {name:<10} idx {a}-{b} ({b - a + 1} h)  {s.index[0]} -> {s.index[-1]}  missing {int(s.isna().sum())}{stats}")
L.append("Causal handling: a missing target is not scored and does not update any detector or filter; lag inputs use the "
         "series forward-filled from earlier observations only.  Drift in this series is SUSPECTED (documented for the "
         "device), not known: no change time is used anywhere.")
text = "\n".join(L)
(out / "data_audit.txt").write_text(text + "\n")
print(text)

fig, ax = plt.subplots(figsize=(10.5, 3.4))
dev = y.iloc[: va_end + 1]                                   # development period only (train + validation)
daily = dev.resample("D").mean()
ax.plot(dev.index, dev.values, color=MUTED, lw=0.4, alpha=0.55, label="Hourly value")
ax.plot(daily.index, daily.values, color="#2a78d6", lw=1.4, label="Daily mean")
for _, r in runs[runs.length >= 24].iterrows():
    ax.axvspan(y.index[int(r.start)], y.index[int(r.end)], color="#eb6834", alpha=0.25, lw=0)
ax.axvspan(y.index[va_end + 1], y.index[-1], color=AXIS, alpha=0.35, lw=0)
for name, a, _ in segs[1:]:
    ax.axvline(y.index[a], color=INK2, lw=0.9)
    label = f" {name} starts" if name != "test" else " reserved test period (values not shown)"
    ax.text(y.index[a], ax.get_ylim()[1], label, va="top", ha="left", fontsize=8, color=INK2)
ax.set_ylabel(f"{TARGET} sensor response")
ax.set_title("UCI Air Quality target series (development period); orange bands = missing runs of 24 h or more", loc="left")
ax.legend(loc="lower right", fontsize=8.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color(AXIS); ax.spines["bottom"].set_color(AXIS)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(out / "figures" / f"fig_aq_series.{ext}", dpi=200)
print(f"\nwrote {out / 'data_audit.txt'} and figures/fig_aq_series.png")
