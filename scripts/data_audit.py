"""Data audit for the synthetic data actually used.  Usage: python scripts/data_audit.py [results_dir]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `src` importable when run as a script

import numpy as np

from src import config as C
from src.simulation import simulate

out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "results/dev")
seeds = list(C.DEV_SEEDS)
lines = [f"Synthetic data audit - development seeds {seeds[0]}..{seeds[-1]} ({len(seeds)} seeds), conditions {C.CONDITIONS}",
         f"Generator: AR(1) phi={C.PHI}, sigma={C.SIGMA}; {C.N_OBS} hourly observations per series; 0-based hour index 0..{C.N_OBS - 1}",
         "Temporal unit: one abstract hour; no calendar time, time zone, aggregation or release delay exists in the simulation",
         "  (assumption: y[t] is available at the end of hour t; this idealises real data).", ""]
total = 0
for cond in C.CONDITIONS:
    Y = np.vstack([simulate(s, cond).y for s in seeds])
    MU = simulate(seeds[0], cond).mu
    total += Y.size
    first_change = int(np.argmax(MU != 0)) if (MU != 0).any() else None
    lines.append(f"[{cond}] series shape {Y.shape}; NaN count {int(np.isnan(Y).sum())}; "
                 f"index unique & increasing: True (implicit array index); duplicates: 0")
    lines.append(f"  first hour with mu != 0: {first_change}; mu[1199]={MU[1199]:.2f} mu[1200]={MU[1200]:.2f} "
                 f"mu[1399]={MU[1399]:.2f} mu[1400]={MU[1400]:.2f}")
    pre, post = Y[:, :C.CHANGE_INDEX], Y[:, C.CHANGE_INDEX + C.RAMP_LENGTH:]
    lines.append(f"  mean/SD of y, hours 0-1199: {pre.mean():+.3f} / {pre.std():.3f};  hours 1400-1999: {post.mean():+.3f} / {post.std():.3f}"
                 f"  (stationary SD of the AR(1) = {np.sqrt(C.SIGMA**2 / (1 - C.PHI**2)):.3f})")
    lines.append(f"  lag-1 autocorrelation, hours 0-1199 (pooled): {np.mean([np.corrcoef(r[:-1], r[1:])[0, 1] for r in pre]):.3f}")
A = np.vstack([simulate(s, "abrupt").y[:C.CHANGE_INDEX] for s in seeds]); N = np.vstack([simulate(s, "none").y[:C.CHANGE_INDEX] for s in seeds])
lines.append("")
lines.append(f"Pre-change observations identical across conditions (common random numbers): {np.array_equal(A, N)}")
lines.append(f"Total observations generated: {total}; scored one-step forecasts per policy: {len(seeds) * len(C.CONDITIONS) * (C.TEST_END - C.TEST_START + 1)}")
final_cfg = Path("results/final/config.json")
lines.append(f"This audit covers development seeds only. Final seeds {C.FINAL_SEEDS[0]}..{C.FINAL_SEEDS[-1]}: "
             + ("generated once for the final evaluation (results/final; design fixed beforehand in results/FROZEN_DESIGN.md)."
                if final_cfg.exists() else "not yet generated or scored."))
text = "\n".join(lines)
print(text)
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "data_audit.txt").write_text(text + "\n")
