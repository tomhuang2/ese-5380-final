# Frozen evaluation design

Recorded 2026-11-25, **before** either final evaluation was run. Everything below was chosen with development
data only: simulation development seeds 0-29, and the Air Quality training and validation periods. The two final
evaluations are the simulation final seeds 1000-1049 and the Air Quality test period (2005-01-16 15:00 to
2005-04-04 14:00). Neither has been generated, run or inspected. Any change made after they run must be reported
as post hoc.

## Shared across both studies

- **Forecast task.** The origin is the end of hour t, after y[t] is observed. The target is y[t+1], one hour ahead.
  The inputs are y[t], y[t-1], y[t-2] and y[t-23] (lags 1, 2, 3 and 24 of the target).
- **Models.**
  - **Ridge AR** (baseline): ridge regression on the four lags plus an intercept, with alpha = 0.01.
  - **State-space** (advanced model): the same lags plus an intercept that follows a random walk, tracked by a
    Kalman filter. The parameters (lag coefficients, noise variance, level-variance ratio lambda) are estimated
    at each fit by maximum likelihood, with lambda on a fixed 10-value grid that includes 0. Between fits only
    the level state is updated, once per hour.
- **Retraining policies**, all applied to each model and all starting from the same fit on the window just
  before the evaluation span:
  - **Frozen:** never refits.
  - **Periodic:** refits on a fixed clock schedule.
  - **CUSUM:** a two-sided CUSUM on standardised one-step residuals. It resets after every alarm, may refit only
    after a realised residual, and is capped at the periodic refit count.
- **Naive references:** persistence; for Air Quality also seasonal naive, y[t+1-24].
- **Prespecified comparisons:**
  - CUSUM vs periodic, within each model (the main question).
  - Periodic vs frozen, within each model.
  - State-space vs ridge, both frozen and both with CUSUM.

  Every other comparison is descriptive.

## Simulation: final seeds 1000-1049

- **Data.** For each seed, 2000 hourly points of y[t] = mu[t] + 0.7 (y[t-1] - mu[t]) + e[t], with e ~ N(0, 1).
  There are three conditions:
  - **Abrupt:** mu jumps 0 -> 2 at hour 1200.
  - **Gradual:** mu ramps from 0.01 at hour 1200 to 2 at hour 1399.
  - **None:** no change.

  The test hours are 1000-1999 and the refit window is the trailing 200 hours.
- **Refit budget.** Periodic refits every 100 test hours (hours 1099, 1199, ..., 1899), which is 9 refits. 9 is
  also the CUSUM cap.
- **Frozen parameters.**

  | Model | Residual scale | k | h |
  |---|---|---|---|
  | Ridge AR | 0.9996 | 0.25 | 8 |
  | State-space | 0.9995 | 0.25 | 5 |

  The residual scale is the pooled one-step validation residual SD on development seeds.
- **Metrics.**
  - **Primary:** overall test MAE (hours 1000-1999).
  - **Secondary:** post-change MAE (hours 1200-1399), pre-change MAE (hours 1000-1199) and actual refit counts.
  - **Recovery time** (abrupt condition only): the hours after hour 1200 at which the 50-hour rolling MAE starts
    25 consecutive hours below **1.1 x 0.7984 = 0.878**. The search starts at hour 1249, the first fully
    post-change window. A run with no recovery before hour 1999 is censored and counted as +inf in medians.
    A secondary margin of 1.2 is also reported.
- **Uncertainty.** The seed is the unit: mean of per-seed metrics with a 95% percentile bootstrap over seeds
  (10,000 resamples). Paired differences use common seeds.
- **Command:**

  ```
  python -m src.experiment run --seeds final --allow-final --policies frozen periodic cusum ss_frozen ss_periodic ss_cusum persistence --params results/dev/selected_params.json --out results/final
  ```

## Air Quality: test hours 7485-9356 (run once)

- **Data.** Target `PT08.S1(CO)`, a sensor response. Missing values coded -200 are never scored and never
  passed to a detector. The lag inputs are forward-filled from earlier values only. The refit window is the
  trailing 720 hours.
- **Refit budget.** Periodic refits weekly (every 168 h), which gives 11 refits in the test. 11 is also the CUSUM
  cap.
- **Frozen parameters**, selected on the validation period (hours 5614-7484) by validation MAE:
  - alpha = 0.01.
  - Ridge CUSUM: k = 0.5, h = 5.
  - State-space CUSUM: k = 0.25, h = 8.
- **CUSUM scale rule.** The scale is each model's own one-step noise SD at the shared initial fit (ridge: residual
  SD with p + 1 degrees of freedom removed; state-space: the maximum-likelihood sigma). At the test it is
  recomputed by this same rule from the 720 hours ending at hour 7484, so no test hour is used. The validation
  validation-period values were 101.31 (ridge) and 74.06 (state-space).
- **Metrics.** MAE in sensor units over observed test targets, actual refits, and skill versus persistence and
  versus seasonal naive (skill = 1 - MAE / reference MAE).
- **Uncertainty.** Circular moving-block bootstrap with 168-hour blocks and 10,000 resamples, applied to MAE, to
  skill and to paired hourly differences in absolute error. Paired comparisons also report the number of full
  weeks in which one policy beats the other.
- **Not computed.** There is no recovery time, because the real change times are unknown. CUSUM refit times are
  reported as *suspected* changes.
- **Command:**

  ```
  python -m src.aq_experiment test --confirm-frozen --out results/air_quality
  ```

  Each run is logged in `results/air_quality/test_run.json`. A rerun with changed parameters is refused unless a
  reason is given, and the reason is logged.

## Execution record

Both final evaluations were run once on 2026-11-25, after this design was recorded and after the parameter files
were checked against the checksums below:

- **Simulation final seeds 1000-1049:** completed 2026-11-25 20:14:20 UTC. Results are in `results/final/`, and
  `config.json` there records the frozen parameters (ridge k = 0.25, h = 8; state-space k = 0.25, h = 5).
- **Air Quality test period:** run 2026-11-25 20:14:29 UTC with parameter fingerprint `597476a4eb691bfa...`, logged
  as "first run" in `results/air_quality/test_run.json`. Results are in `results/air_quality/` (`test_*.csv`,
  `tables_test.md`).

Only presentation code was changed afterwards: figure titles and table labels, so that "final" and "development"
are named correctly. No analysis code was changed.
On 2026-11-26 the paper's figure legends and table labels were also renamed to the course readings' terms
(persistence -> naive forecast; skill -> baseline-relative skill). The result files keep the policy name
`persistence`. No analysis code or result file was changed.

## Checksums of the frozen parameter files

- `results/dev/selected_params.json`: SHA-256 `01aeecf1fa943b312e6861b97009752a81953ec9a334fbd0b7669c9be5e8053b`
- `results/air_quality/aq_selected_params.json`: SHA-256 `ef56fc018b0282743559bf7187a33b8c09b742d439ae5ce6d79a5190350bb78a`.
  Its parameter fingerprint, which excludes timestamps, is
  `597476a4eb691bfa82a598f796ee86c571a007f668229b55afc190a24b9f9bc9`.
