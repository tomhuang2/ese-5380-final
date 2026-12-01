# When should a forecasting model be retrained? (ESE 5380, Topic 14)

**Research question.** Under a fixed retraining budget, can error-triggered retraining (a two-sided CUSUM on
one-step forecast errors) achieve lower one-step error and faster recovery after regime changes than retraining
on a fixed schedule?

**Status (2026-11-25).** All experiments are complete:

- The design was written down in [`results/FROZEN_DESIGN.md`](results/FROZEN_DESIGN.md) before either final
  evaluation was run: simulation final seeds 1000-1049 and the UCI Air Quality test period.
- Each final evaluation was then run once.
- 83 tests pass.
- Rerunning the whole pipeline into an empty folder reproduces every reported number exactly.

## Main results

### Simulation: 50 final seeds, abrupt mean shift (known change at hour 1200)

MAE is in units of y (innovation SD = 1). Values are means of per-seed values, with 95% bootstrap intervals over
seeds in brackets. Each seed contributes 1000 scored hours; the post-change window is hours 1200-1399. Recovery is
the median number of hours until the 50-hour rolling MAE stays below 0.878 for 25 hours.

| Model · policy | Refits | Overall MAE | Post-change MAE | Median recovery (h) |
|---|---|---|---|---|
| Ridge AR · Frozen | 0 | 0.932 [0.917, 0.949] | 0.972 [0.948, 0.998] | 246 [203, 318] (6/50 never recover) |
| Ridge AR · Periodic | 9 | 0.826 [0.821, 0.832] | 0.914 [0.896, 0.933] | 132 [119, 143] |
| Ridge AR · CUSUM | 5.3 | **0.817** [0.812, 0.821] | **0.857** [0.844, 0.871] | **84** [75, 95] |
| State-space · Frozen | 0 | 0.834 [0.825, 0.843] | 0.884 [0.862, 0.907] | 84 [60, 154] |
| State-space · Periodic | 9 | 0.821 [0.815, 0.826] | 0.873 [0.856, 0.891] | 101 [81, 125] |
| State-space · CUSUM | 9 | **0.815** [0.809, 0.821] | **0.838** [0.824, 0.852] | **67** [51, 80] |
| Naive forecast (`persistence`; reference) | 0 | 0.862 [0.857, 0.867] | 0.867 [0.854, 0.881] | n/a (see note) |

Paired comparisons on the same seeds, CUSUM minus periodic:

- **Ridge AR:**
  - Overall MAE: -0.010 [-0.013, -0.007], better in 42/50 seeds.
  - Post-change MAE: -0.057 [-0.070, -0.046], better in 48/50 seeds.
  - Recovery: earlier in 36/50 seeds.
- **State-space:**
  - Overall MAE: -0.006 [-0.008, -0.003], better in 37/50 seeds.
  - Post-change MAE: -0.035 [-0.046, -0.025], better in 45/50 seeds.
  - Recovery: earlier in 30/50 seeds.
- **Gradual and no-shift conditions:** the advantage is small (ridge, overall MAE: -0.004 gradual, -0.003 no
  shift) or about zero (state-space, gradual). The full tables are in
  [`results/final/tables.md`](results/final/tables.md).

Even without refitting, the state-space model beats the frozen ridge model by 0.098 overall MAE after an abrupt
shift (50/50 seeds), so retraining has much less left to fix for that model.

Note: persistence's normal error (about 0.86) sits just below the recovery threshold, so its "recovery" time measures
noise and is not reported.

### UCI Air Quality: reserved test period, 2005-01-16 to 2005-04-04 (suspected drift, run once)

The target is `PT08.S1(CO)`, a sensor response; MAE is in sensor units. 1786 hours were scored (86 missing hours are
not scored). Intervals come from a circular moving-block bootstrap with 168-hour blocks. Skill is
1 - MAE / persistence MAE.

| Model · policy | Refits | MAE [95% CI] | Skill vs persistence |
|---|---|---|---|
| Ridge AR · Frozen | 0 | 60.2 [54.3, 66.0] | 0.072 [0.028, 0.108] |
| Ridge AR · Periodic (weekly) | 11 | 60.2 [54.7, 65.5] | 0.072 [0.019, 0.118] |
| Ridge AR · CUSUM | 8 | 60.6 [55.0, 66.0] | 0.066 [0.013, 0.112] |
| State-space · Frozen | 0 | 57.9 [51.8, 63.6] | 0.109 [0.064, 0.148] |
| State-space · Periodic (weekly) | 11 | 57.8 [51.8, 63.3] | 0.110 [0.060, 0.155] |
| State-space · CUSUM | 11 | 58.0 [51.9, 63.8] | 0.106 [0.059, 0.146] |
| Persistence / seasonal naive | 0 | 64.9 / 142.4 | 0 / -1.19 |

Paired differences on the same hours:

- **CUSUM minus periodic** shows no clear difference for either model: +0.41 [-0.22, +1.13] for the ridge and
  +0.29 [-0.29, +0.94] for the state-space model.
- **Periodic minus frozen** is about zero for both models.
- **State-space minus ridge** (both frozen) is -2.38 [-3.57, -1.09], better in 9 of 11 full weeks.
- **One CUSUM alarm is a data artifact.** Both CUSUM policies alarmed at the first hour after a 76-hour data gap
  (2005-02-11 21:00), where the forecast used lag values carried forward from three days earlier. Full results:
  [`results/air_quality/tables_test.md`](results/air_quality/tables_test.md).

**Reading.** When the change is known and abrupt, error-triggered retraining beat a fixed schedule at equal or lower
refit cost, mainly by recovering sooner. On this real sensor series, in this period, neither retraining schedule beat
no retraining, and the model that updates its level online was the reliable improvement.

## Design

### Forecast task and data

- **Forecast task.** The origin is the end of hour t, after y[t] is observed. The target is y[t+1]. The inputs are
  y[t], y[t-1], y[t-2] and y[t-23] (lags 1, 2, 3 and 24). All hour indices are 0-based.
- **Simulation.** For each seed, 2000 hourly points of y[t] = mu[t] + 0.7 (y[t-1] - mu[t]) + e[t], with
  e ~ N(0, 1). There are three conditions:
  - **Abrupt:** mu goes 0 -> 2 at hour 1200.
  - **Gradual:** mu[1200+j] = 2(j+1)/200, so it reaches 2 at hour 1399.
  - **No shift:** mu stays 0.

  Training covers hours 0-499, validation 500-999 and test 1000-1999. Development seeds 0-29 are used for all
  tuning; final seeds 1000-1049 were run once. A seed uses the same noise in every condition (common random
  numbers).
- **UCI Air Quality.** The target is `PT08.S1(CO)`. There are 9357 hourly rows (2004-03-10 18:00 to 2005-04-04
  14:00, a fixed clock with no daylight-saving jumps). Values coded -200 become missing; there are 366 missing
  hours in the target, the longest run being 76 h. The split is chronological 60/20/20: train 0-5613, validation
  5614-7484, test 7485-9356. Lag inputs are forward-filled from earlier values only. A missing target is never
  scored and never passed to a detector. Audit: [`results/air_quality/data_audit.txt`](results/air_quality/data_audit.txt).

### Models and retraining policies

- **Ridge AR (baseline).** Ridge regression on the four lags plus an intercept, with alpha = 0.01; on both datasets
  the alpha grid makes no measurable difference.
- **State-space model (advanced).** `src/statespace.py`. Ch. 5-6, local-level dynamic regression:

  ```
  y[s] = level[s] + beta' x[s] + eps[s],   level[s] = level[s-1] + eta[s],
  eps ~ N(0, sigma2),   eta ~ N(0, lam * sigma2)
  ```

  - At each fit, `beta`, `sigma2` and `lam` are estimated by maximum likelihood (Kalman filter), with `lam` on a
    fixed grid that includes 0. With `lam` = 0 the model is the baseline regression.
  - Between fits the parameters stay fixed and only the level is updated, one Kalman step per hour.
- **Retraining policies**, applied identically to both models. Every policy starts from the same fit on the window
  just before the evaluation span. Refits use a trailing window of 200 h (simulation) or 720 h (Air Quality).
  - **Frozen:** never refits.
  - **Periodic:** refits every 100 h (simulation, 9 refits) or every 168 h (Air Quality, 11 refits).
  - **CUSUM:** refits when either statistic exceeds h, then resets. With z[t] = e[t] / scale:

    ```
    S+[t] = max(0, S+[t-1] + z[t] - k)
    S-[t] = max(0, S-[t-1] - z[t] - k)
    ```

    It is capped at the periodic refit count, and actual refit counts are reported.

### What was selected, where

| Quantity | Chosen on | Rule | Value |
|---|---|---|---|
| Ridge alpha (simulation) | Dev seeds, validation hours 500-999 | Lowest mean validation MAE | 0.01 |
| CUSUM scale (simulation) | Dev seeds, validation hours | Pooled one-step residual SD | Ridge 0.9996; state-space 0.9995 |
| CUSUM k, h (simulation) | Dev seeds, test hours of dev seeds | Lowest mean overall MAE over the three conditions | Ridge 0.25, 8; state-space 0.25, 5 |
| Ridge alpha (Air Quality) | Validation period | Frozen-model validation MAE | 0.01 |
| CUSUM k, h (Air Quality) | Validation period | Validation MAE | Ridge 0.5, 5; state-space 0.25, 8 |
| CUSUM scale (Air Quality) | The 720 h before the evaluation span | Model's own one-step noise SD | Test: ridge 86.1; state-space 64.2 |
| State-space lam | Each fit window | Maximum likelihood on a fixed grid | Varies by fit |

The (k, h) grid is k in {0.25, 0.5, 1} and h in {3, 5, 8, 12}.

### Metrics and uncertainty

- **Metrics:** MAE (primary), post-change MAE, actual refit counts, recovery time (simulation, abrupt condition
  only) and skill versus naive references (Air Quality).
- **Recovery rule:** the hours after the change at which the 50-hour rolling MAE starts 25 consecutive hours below
  1.1 x the development validation MAE. The search starts at the first fully post-change window. A run with no
  recovery is censored.
- **Uncertainty:** in the simulation the seed is the unit (percentile bootstrap over seeds, paired on common seeds).
  For the single Air Quality series, a moving-block bootstrap with 1-week blocks is used.

## Leakage safeguards

- **Hard causal cuts.** Every fit, feature and forecast receives the series cut at the current hour. A forecast is
  stored before its target is read, and detectors see only realised residuals. The tests corrupt everything after
  an hour t0 and check that all forecasts and refit decisions up to t0 are bit-identical, for both models and all
  policies.
- **No change information.** The change hour and mu are never inputs to a model or policy; they are used only for
  evaluation.
- **No tuning on final data.** Selection commands refuse final seeds even with `--allow-final`. A final run must use
  the frozen parameter file, with no `--k`/`--h` overrides.
- **Air Quality test hours are physically unavailable during tuning.** Development cuts the arrays at the end of
  validation, and a test checks that corrupting every test hour leaves all tuning outputs bit-identical. The test
  command requires `--confirm-frozen`, logs every run in `results/air_quality/test_run.json`, and refuses a rerun
  with changed parameters unless a reason is given.
- **Training-window preprocessing only.** The state-space model standardises each fit window with that window's own
  mean and SD. No scaler is ever fitted across splits.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # numpy, pandas, scikit-learn, scipy, matplotlib, pytest
python -m pytest                           # 83 tests, a few seconds

# Simulation: tuning on development seeds 0-29. Run in this order; each step adds to selected_params.json.
python -m src.experiment select-alpha --seeds dev --out results/dev
python -m src.experiment ss-scale --seeds dev --params results/dev/selected_params.json --out results/dev
python -m src.experiment select-cusum --model ridge --seeds dev --params results/dev/selected_params.json --out results/dev
python -m src.experiment select-cusum --model ss --seeds dev --params results/dev/selected_params.json --out results/dev
python -m src.experiment run --seeds dev --policies frozen periodic cusum ss_frozen ss_periodic ss_cusum persistence \
    --params results/dev/selected_params.json --out results/dev
python -m src.plots --results results/dev
python scripts/make_tables.py results/dev > results/dev/tables.md
python scripts/data_audit.py results/dev
python -m src.experiment timing-example --seed 0 --origin 1199     # hand-checked input/target timing

# Simulation: final seeds 1000-1049, frozen parameters
python -m src.experiment run --seeds final --allow-final --policies frozen periodic cusum ss_frozen ss_periodic ss_cusum persistence \
    --params results/dev/selected_params.json --out results/final
python -m src.plots --results results/final
python scripts/make_tables.py results/final > results/final/tables.md

# UCI Air Quality
python scripts/download_air_quality.py                    # downloads and verifies SHA-256 checksums
python scripts/air_quality_audit.py results/air_quality
python -m src.aq_experiment develop --out results/air_quality
python -m src.aq_experiment test --confirm-frozen --out results/air_quality
```

- **Runtime.** The whole pipeline takes about a minute on a laptop. It was run with Python 3.13.2, numpy 2.5.4,
  pandas 3.0.6, scikit-learn 1.9.1 and matplotlib 3.11.2 on macOS.
- **Determinism.** Seeded NumPy generators, closed-form or grid-based fits and seeded bootstraps make every step
  deterministic. A full rerun into an empty folder on 2026-11-25 reproduced every per-seed metric and selected
  parameter exactly. On other OS or BLAS versions, the last floating-point digit (about 1e-16) can differ.
- **Data access.** UCI Machine Learning Repository, Air Quality (dataset 360), licensed CC BY 4.0. The UCI page
  asks users to cite De Vito et al., *Sensors and Actuators B: Chemical*, vol. 129, no. 2, 2008. The raw files are
  not redistributed: the download script fetches them into `data/raw/air_quality/`, and `src/data.py` checks the
  file hash on every load. No credentials or keys are needed. The simulation needs no data.

## Layout

```
src/config.py          constants: segments, seeds, grids, Air Quality protocol (0-based hour indices)
src/simulation.py      AR(1) generator with known mean shifts (seeded)
src/data.py            UCI Air Quality loader: checksum, -200 -> NaN, hourly grid, causal forward fill
src/features.py        lag design matrices with hard causal cuts
src/models.py          ridge AR baseline; naive (`persistence`) and seasonal-naive references
src/statespace.py      local-level dynamic regression with a Kalman filter (the advanced model)
src/detectors.py       two-sided CUSUM
src/policies.py        frozen, periodic and CUSUM-triggered refit policies
src/backtest.py        the causal event loop shared by every experiment
src/metrics.py         MAE, rolling MAE, recovery rule, seed and block bootstraps
src/experiment.py      simulation CLI: select-alpha | ss-scale | select-cusum | run | timing-example
src/aq_experiment.py   Air Quality CLI: develop | test
src/plots.py           simulation figures
scripts/               download_air_quality.py, air_quality_audit.py, data_audit.py, make_tables.py, make_paper_tables.py, make_paper_figures.py
tests/                 83 tests: alignment, simulation, policies, leakage, state-space, Air Quality protocol
results/dev/           development-seed results (the data used to select the settings)
results/final/         final-seed results (run once)
results/air_quality/   audit, validation runs (dev_*), test results (test_*, run once), figures
results/FROZEN_DESIGN.md  the design fixed before the final runs and the execution record
```

## Limitations

- **The (k, h) selection ignored refit cost.** As a result, the state-space CUSUM used its full budget, even though
  h = 12 reached similar development accuracy with about 1 refit
  ([`results/dev/figures/fig4_cost_accuracy.png`](results/dev/figures/fig4_cost_accuracy.png)).
- **CUSUM can spend its budget early.** On the Air Quality validation period, the state-space CUSUM used all 11
  refits by Nov 22.
- **The real-data evidence is limited.** It is one series and an 11-week test period, and the change times are
  unknown, so CUSUM refits are suspected changes, not detections. Recovery time is not defined for real data.
- **The simulated effects are small overall** (about 1% of overall MAE). They are concentrated in the hours right
  after a change.

## AI assistance

Code, tests, figures and documentation were produced with Claude Code (Anthropic) under the author's direction. The
author chose the research question, the redesign (adding Air Quality and the state-space model) and the decision to freeze the design before the final runs. All numbers in this README
come from the result files listed above, produced by the code in this repository.
