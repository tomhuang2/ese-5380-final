### Table 1. One-step MAE by policy and condition (development seeds 0-29, n = 30 seeds)

Units: same as y (innovation SD 1). Cell = mean of per-seed MAE [95% percentile-bootstrap CI over seeds]. Test hours 1000-1999 (0-based). Scored cases per seed: overall 1000, pre-change 200, post-change 200. Refit budget for CUSUM = 9 (the periodic count). CUSUM rows are in-sample for its (k, h) selection on these seeds.

| Condition | Model · policy | Refits (actual) | Overall MAE (h 1000-1999) | Pre-change MAE (h 1000-1199) | Post-change MAE (h 1200-1399) |
|---|---|---|---|---|---|
| Abrupt | Ridge AR · Frozen | 0 | 0.949 [0.924, 0.977] | 0.802 [0.786, 0.819] | 0.989 [0.952, 1.029] |
| Abrupt | Ridge AR · Periodic | 9 | 0.828 [0.819, 0.837] | 0.803 [0.786, 0.821] | 0.907 [0.884, 0.929] |
| Abrupt | Ridge AR · CUSUM-triggered | 5.1 (max 9) | 0.819 [0.810, 0.827] | 0.801 [0.784, 0.818] | 0.852 [0.834, 0.870] |
| Abrupt | State-space · Frozen | 0 | 0.846 [0.834, 0.858] | 0.801 [0.785, 0.818] | 0.913 [0.883, 0.944] |
| Abrupt | State-space · Periodic | 9 | 0.820 [0.811, 0.828] | 0.804 [0.787, 0.822] | 0.858 [0.839, 0.877] |
| Abrupt | State-space · CUSUM-triggered | 9.0 (max 9) | 0.815 [0.807, 0.823] | 0.806 [0.789, 0.823] | 0.833 [0.816, 0.850] |
| Abrupt | Persistence (reference) | 0 | 0.865 [0.857, 0.873] | 0.861 [0.844, 0.878] | 0.864 [0.845, 0.884] |
| Gradual | Ridge AR · Frozen | 0 | 0.926 [0.905, 0.949] | 0.802 [0.786, 0.819] | 0.871 [0.847, 0.896] |
| Gradual | Ridge AR · Periodic | 9 | 0.818 [0.810, 0.826] | 0.803 [0.786, 0.821] | 0.849 [0.829, 0.870] |
| Gradual | Ridge AR · CUSUM-triggered | 5.8 (max 9) | 0.814 [0.806, 0.821] | 0.801 [0.784, 0.818] | 0.831 [0.813, 0.850] |
| Gradual | State-space · Frozen | 0 | 0.844 [0.832, 0.856] | 0.801 [0.785, 0.818] | 0.848 [0.828, 0.868] |
| Gradual | State-space · Periodic | 9 | 0.813 [0.804, 0.821] | 0.804 [0.787, 0.822] | 0.823 [0.805, 0.841] |
| Gradual | State-space · CUSUM-triggered | 8.9 (max 9) | 0.811 [0.803, 0.819] | 0.806 [0.789, 0.823] | 0.820 [0.802, 0.837] |
| Gradual | Persistence (reference) | 0 | 0.865 [0.856, 0.873] | 0.861 [0.844, 0.878] | 0.863 [0.844, 0.883] |
| No shift | Ridge AR · Frozen | 0 | 0.807 [0.798, 0.815] | 0.802 [0.786, 0.819] | 0.804 [0.785, 0.822] |
| No shift | Ridge AR · Periodic | 9 | 0.808 [0.800, 0.816] | 0.803 [0.786, 0.821] | 0.807 [0.789, 0.825] |
| No shift | Ridge AR · CUSUM-triggered | 3.1 (max 5) | 0.804 [0.795, 0.812] | 0.801 [0.784, 0.818] | 0.801 [0.783, 0.820] |
| No shift | State-space · Frozen | 0 | 0.805 [0.796, 0.812] | 0.801 [0.785, 0.818] | 0.801 [0.783, 0.820] |
| No shift | State-space · Periodic | 9 | 0.810 [0.801, 0.818] | 0.804 [0.787, 0.822] | 0.808 [0.790, 0.827] |
| No shift | State-space · CUSUM-triggered | 9.0 (max 9) | 0.809 [0.800, 0.817] | 0.806 [0.789, 0.823] | 0.810 [0.791, 0.828] |
| No shift | Persistence (reference) | 0 | 0.865 [0.856, 0.873] | 0.861 [0.844, 0.878] | 0.863 [0.844, 0.883] |

### Table 2. Paired differences on common seeds (first minus second; negative = first is better; n = 30)

| Comparison | Condition | Overall MAE diff [95% CI] | Seeds better | Post-change MAE diff [95% CI] | Seeds better |
|---|---|---|---|---|---|
| CUSUM vs periodic, ridge AR (main question) | Abrupt | -0.009 [-0.014, -0.005] | 25/30 | -0.055 [-0.070, -0.040] | 28/30 |
| CUSUM vs periodic, ridge AR (main question) | Gradual | -0.004 [-0.007, -0.002] | 24/30 | -0.018 [-0.025, -0.011] | 26/30 |
| CUSUM vs periodic, ridge AR (main question) | No shift | -0.004 [-0.006, -0.001] | 22/30 | -0.006 [-0.010, -0.002] | 21/30 |
| CUSUM vs periodic, state-space | Abrupt | -0.004 [-0.007, -0.001] | 27/30 | -0.025 [-0.035, -0.016] | 28/30 |
| CUSUM vs periodic, state-space | Gradual | -0.002 [-0.004, +0.001] | 20/30 | -0.003 [-0.008, +0.001] | 14/30 |
| CUSUM vs periodic, state-space | No shift | -0.001 [-0.003, +0.001] | 18/30 | +0.001 [-0.001, +0.004] | 11/30 |
| Periodic vs frozen, ridge AR | Abrupt | -0.121 [-0.150, -0.096] | 30/30 | -0.082 [-0.122, -0.046] | 23/30 |
| Periodic vs frozen, ridge AR | Gradual | -0.107 [-0.133, -0.086] | 30/30 | -0.022 [-0.040, -0.006] | 20/30 |
| Periodic vs frozen, ridge AR | No shift | +0.001 [-0.003, +0.005] | 8/30 | +0.003 [-0.002, +0.008] | 14/30 |
| Periodic vs frozen, state-space | Abrupt | -0.027 [-0.038, -0.016] | 22/30 | -0.055 [-0.082, -0.029] | 21/30 |
| Periodic vs frozen, state-space | Gradual | -0.031 [-0.043, -0.020] | 24/30 | -0.026 [-0.039, -0.014] | 21/30 |
| Periodic vs frozen, state-space | No shift | +0.005 [+0.002, +0.007] | 2/30 | +0.007 [+0.003, +0.011] | 8/30 |
| State-space vs ridge AR, both frozen | Abrupt | -0.103 [-0.124, -0.084] | 30/30 | -0.076 [-0.097, -0.055] | 29/30 |
| State-space vs ridge AR, both frozen | Gradual | -0.082 [-0.099, -0.066] | 30/30 | -0.023 [-0.035, -0.012] | 23/30 |
| State-space vs ridge AR, both frozen | No shift | -0.002 [-0.005, +0.000] | 15/30 | -0.002 [-0.006, +0.000] | 15/30 |
| State-space vs ridge AR, both CUSUM | Abrupt | -0.003 [-0.006, +0.000] | 21/30 | -0.019 [-0.025, -0.013] | 24/30 |
| State-space vs ridge AR, both CUSUM | Gradual | -0.003 [-0.005, -0.000] | 19/30 | -0.012 [-0.017, -0.006] | 24/30 |
| State-space vs ridge AR, both CUSUM | No shift | +0.005 [+0.002, +0.007] | 5/30 | +0.008 [+0.005, +0.012] | 5/30 |

### Table 3. Ridge penalty selection on the chronological validation segment (hours 500-999; model fit on hours 24-499; n = 30 development seeds)

| alpha | Mean validation MAE | 95% CI |
|---|---|---|
| 0.01 (selected) | 0.7984 | [0.7891, 0.8080] |
| 0.1 | 0.7984 | [0.7891, 0.8080] |
| 1 | 0.7984 | [0.7891, 0.8080] |
| 10 | 0.7986 | [0.7892, 0.8082] |
| 100 | 0.8046 | [0.7947, 0.8150] |

CUSUM residual scales (pooled one-step validation residual SD): ridge 0.9996, state-space 0.9995 (state-space validation MAE 0.7984).
State-space level-variance ratio fitted on the training segment (hours 24-499), seeds per value: lam = 0: 22, lam = 1e-05: 1, lam = 0.0001: 5, lam = 0.0003: 2.

### Table 4a. CUSUM (k, h) selection, Ridge AR (development seeds 0-29; criterion = mean overall MAE over the three conditions; selection data, so in-sample)

| Rank | k | h | Criterion | Mean refits | Refits before the change | Refits, no-shift condition | Share of runs hitting the budget (abrupt) |
|---|---|---|---|---|---|---|---|
| 1 (selected) | 0.25 | 8 | 0.8122 | 4.66 | 0.80 | 3.07 | 0.03 |
| 2 | 0.5 | 5 | 0.8143 | 3.82 | 0.73 | 2.57 | 0.03 |
| 3 | 0.25 | 12 | 0.8146 | 2.28 | 0.33 | 1.03 | 0.00 |
| 4 | 0.25 | 5 | 0.8170 | 9.00 | 3.10 | 9.00 | 1.00 |
| 5 | 0.5 | 8 | 0.8181 | 1.40 | 0.13 | 0.50 | 0.00 |
| 6 | 1 | 3 | 0.8203 | 2.19 | 0.47 | 1.30 | 0.00 |
| 7 | 0.5 | 12 | 0.8222 | 0.76 | 0.00 | 0.03 | 0.00 |
| 8 | 0.5 | 3 | 0.8266 | 9.00 | 3.60 | 9.00 | 1.00 |
| 9 | 1 | 5 | 0.8325 | 0.60 | 0.03 | 0.07 | 0.00 |
| 10 | 1 | 8 | 0.8478 | 0.38 | 0.00 | 0.00 | 0.00 |
| 11 | 1 | 12 | 0.8668 | 0.18 | 0.00 | 0.00 | 0.00 |
| 12 | 0.25 | 3 | 0.8869 | 9.00 | 8.60 | 9.00 | 1.00 |
| periodic (reference) |  |  | 0.8181 | 9.00 | 2.00 | 9.00 | 1.00 |

### Table 4b. CUSUM (k, h) selection, State-space (development seeds 0-29; criterion = mean overall MAE over the three conditions; selection data, so in-sample)

| Rank | k | h | Criterion | Mean refits | Refits before the change | Refits, no-shift condition | Share of runs hitting the budget (abrupt) |
|---|---|---|---|---|---|---|---|
| 1 (selected) | 0.25 | 5 | 0.8119 | 8.96 | 3.23 | 8.97 | 0.97 |
| 2 | 0.25 | 12 | 0.8125 | 0.97 | 0.27 | 0.63 | 0.00 |
| 3 | 0.25 | 8 | 0.8129 | 2.77 | 0.67 | 2.37 | 0.00 |
| 4 | 0.5 | 3 | 0.8129 | 8.99 | 3.70 | 9.00 | 0.97 |
| 5 | 0.5 | 5 | 0.8135 | 2.59 | 0.63 | 2.00 | 0.00 |
| 6 | 0.5 | 8 | 0.8149 | 0.86 | 0.10 | 0.47 | 0.00 |
| 7 | 1 | 3 | 0.8158 | 1.76 | 0.33 | 1.23 | 0.00 |
| 8 | 0.5 | 12 | 0.8159 | 0.41 | 0.00 | 0.00 | 0.00 |
| 9 | 0.25 | 3 | 0.8197 | 9.00 | 8.43 | 9.00 | 1.00 |
| 10 | 1 | 5 | 0.8213 | 0.39 | 0.03 | 0.07 | 0.00 |
| 11 | 1 | 8 | 0.8283 | 0.09 | 0.00 | 0.00 | 0.00 |
| 12 | 1 | 12 | 0.8305 | 0.02 | 0.00 | 0.00 | 0.00 |
| periodic (reference) |  |  | 0.8141 | 9.00 | 2.00 | 9.00 | 1.00 |

### Table 5a. Recovery after the abrupt change, margin 1.1 (primary rule; development seeds 0-29)

Recovery = hours after hour 1200 at which the 50-h rolling MAE starts a run of 25 consecutive hours below 0.878 (1.1 x the development validation MAE); the search starts at the first fully post-change window (hour 1249), so the minimum is 49. Censored = no such run before hour 1999; censored runs count as +inf, so the median is still defined while fewer than half are censored.

| Model · policy | Median recovery, h [95% CI] | Censored | Earlier than periodic (same model) / tied / later |
|---|---|---|---|
| Ridge AR · Frozen | 291 [152, 363] | 8/30 | 5 / 3 / 22 |
| Ridge AR · Periodic | 140 [117, 165] | 0/30 |  |
| Ridge AR · CUSUM-triggered | 81 [64, 114] | 0/30 | 19 / 6 / 5 |
| State-space · Frozen | 118 [94, 179] | 0/30 | 7 / 4 / 19 |
| State-space · Periodic | 109 [76, 132] | 0/30 |  |
| State-space · CUSUM-triggered | 62 [50, 83] | 0/30 | 20 / 7 / 3 |
| Persistence (reference) | 83 [59, 147] | 0/30 | 12 / 6 / 12 |

### Table 5b. Recovery after the abrupt change, margin 1.2 (secondary margin; development seeds 0-29)

Recovery = hours after hour 1200 at which the 50-h rolling MAE starts a run of 25 consecutive hours below 0.958 (1.2 x the development validation MAE); the search starts at the first fully post-change window (hour 1249), so the minimum is 49. Censored = no such run before hour 1999; censored runs count as +inf, so the median is still defined while fewer than half are censored.

| Model · policy | Median recovery, h [95% CI] | Censored | Earlier than periodic (same model) / tied / later |
|---|---|---|---|
| Ridge AR · Frozen | 100 [50, 156] | 1/30 | 11 / 6 / 13 |
| Ridge AR · Periodic | 111 [75, 130] | 0/30 |  |
| Ridge AR · CUSUM-triggered | 49 [49, 55] | 0/30 | 21 / 8 / 1 |
| State-space · Frozen | 81 [49, 114] | 0/30 | 6 / 9 / 15 |
| State-space · Periodic | 52 [49, 62] | 0/30 |  |
| State-space · CUSUM-triggered | 49 [49, 49] | 0/30 | 15 / 15 / 0 |
| Persistence (reference) | 49 [49, 50] | 0/30 | 21 / 5 / 4 |
