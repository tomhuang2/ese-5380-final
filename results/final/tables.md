### Table 1. One-step MAE by policy and condition (final seeds 1000-1049, n = 50 seeds)

Units: same as y (innovation SD 1). Cell = mean of per-seed MAE [95% percentile-bootstrap CI over seeds]. Test hours 1000-1999 (0-based). Scored cases per seed: overall 1000, pre-change 200, post-change 200. Refit budget for CUSUM = 9 (the periodic count). Final seeds: all parameters were frozen on development seeds before these seeds were generated.

| Condition | Model · policy | Refits (actual) | Overall MAE (h 1000-1999) | Pre-change MAE (h 1000-1199) | Post-change MAE (h 1200-1399) |
|---|---|---|---|---|---|
| Abrupt | Ridge AR · Frozen | 0 | 0.932 [0.917, 0.949] | 0.805 [0.793, 0.816] | 0.972 [0.948, 0.998] |
| Abrupt | Ridge AR · Periodic | 9 | 0.826 [0.821, 0.832] | 0.806 [0.794, 0.817] | 0.914 [0.896, 0.933] |
| Abrupt | Ridge AR · CUSUM-triggered | 5.3 (max 9) | 0.817 [0.812, 0.821] | 0.804 [0.793, 0.815] | 0.857 [0.844, 0.871] |
| Abrupt | State-space · Frozen | 0 | 0.834 [0.825, 0.843] | 0.807 [0.795, 0.819] | 0.884 [0.862, 0.907] |
| Abrupt | State-space · Periodic | 9 | 0.821 [0.815, 0.826] | 0.809 [0.797, 0.821] | 0.873 [0.856, 0.891] |
| Abrupt | State-space · CUSUM-triggered | 9 | 0.815 [0.809, 0.821] | 0.807 [0.795, 0.819] | 0.838 [0.824, 0.852] |
| Abrupt | Persistence (reference) | 0 | 0.862 [0.857, 0.867] | 0.862 [0.849, 0.875] | 0.867 [0.854, 0.881] |
| Gradual | Ridge AR · Frozen | 0 | 0.911 [0.898, 0.926] | 0.805 [0.793, 0.816] | 0.867 [0.851, 0.883] |
| Gradual | Ridge AR · Periodic | 9 | 0.817 [0.812, 0.823] | 0.806 [0.794, 0.817] | 0.854 [0.841, 0.868] |
| Gradual | Ridge AR · CUSUM-triggered | 5.7 (max 9) | 0.813 [0.808, 0.818] | 0.804 [0.793, 0.815] | 0.834 [0.821, 0.847] |
| Gradual | State-space · Frozen | 0 | 0.832 [0.823, 0.841] | 0.807 [0.795, 0.819] | 0.840 [0.824, 0.855] |
| Gradual | State-space · Periodic | 9 | 0.813 [0.808, 0.818] | 0.809 [0.797, 0.821] | 0.829 [0.815, 0.843] |
| Gradual | State-space · CUSUM-triggered | 9 | 0.812 [0.807, 0.819] | 0.807 [0.795, 0.819] | 0.823 [0.810, 0.838] |
| Gradual | Persistence (reference) | 0 | 0.862 [0.857, 0.867] | 0.862 [0.849, 0.875] | 0.865 [0.852, 0.879] |
| No shift | Ridge AR · Frozen | 0 | 0.806 [0.801, 0.811] | 0.805 [0.793, 0.816] | 0.811 [0.797, 0.826] |
| No shift | Ridge AR · Periodic | 9 | 0.806 [0.801, 0.811] | 0.806 [0.794, 0.817] | 0.813 [0.799, 0.827] |
| No shift | Ridge AR · CUSUM-triggered | 2.9 (max 7) | 0.804 [0.799, 0.808] | 0.804 [0.793, 0.815] | 0.811 [0.797, 0.825] |
| No shift | State-space · Frozen | 0 | 0.808 [0.802, 0.814] | 0.807 [0.795, 0.819] | 0.813 [0.799, 0.828] |
| No shift | State-space · Periodic | 9 | 0.809 [0.804, 0.814] | 0.809 [0.797, 0.821] | 0.815 [0.801, 0.830] |
| No shift | State-space · CUSUM-triggered | 9.0 (max 9) | 0.807 [0.802, 0.812] | 0.807 [0.795, 0.819] | 0.815 [0.801, 0.829] |
| No shift | Persistence (reference) | 0 | 0.862 [0.857, 0.867] | 0.862 [0.849, 0.875] | 0.865 [0.852, 0.879] |

### Table 2. Paired differences on common seeds (first minus second; negative = first is better; n = 50)

| Comparison | Condition | Overall MAE diff [95% CI] | Seeds better | Post-change MAE diff [95% CI] | Seeds better |
|---|---|---|---|---|---|
| CUSUM vs periodic, ridge AR (main question) | Abrupt | -0.010 [-0.013, -0.007] | 42/50 | -0.057 [-0.070, -0.046] | 48/50 |
| CUSUM vs periodic, ridge AR (main question) | Gradual | -0.004 [-0.006, -0.003] | 37/50 | -0.020 [-0.026, -0.014] | 41/50 |
| CUSUM vs periodic, ridge AR (main question) | No shift | -0.003 [-0.004, -0.001] | 38/50 | -0.002 [-0.006, +0.001] | 29/50 |
| CUSUM vs periodic, state-space | Abrupt | -0.006 [-0.008, -0.003] | 37/50 | -0.035 [-0.046, -0.025] | 45/50 |
| CUSUM vs periodic, state-space | Gradual | -0.000 [-0.003, +0.003] | 33/50 | -0.005 [-0.010, -0.001] | 30/50 |
| CUSUM vs periodic, state-space | No shift | -0.002 [-0.004, -0.001] | 34/50 | -0.001 [-0.003, +0.002] | 28/50 |
| Periodic vs frozen, ridge AR | Abrupt | -0.105 [-0.122, -0.091] | 50/50 | -0.057 [-0.078, -0.038] | 38/50 |
| Periodic vs frozen, ridge AR | Gradual | -0.093 [-0.108, -0.080] | 50/50 | -0.013 [-0.023, -0.003] | 31/50 |
| Periodic vs frozen, ridge AR | No shift | +0.000 [-0.003, +0.003] | 20/50 | +0.002 [-0.003, +0.006] | 24/50 |
| Periodic vs frozen, state-space | Abrupt | -0.013 [-0.021, -0.006] | 31/50 | -0.011 [-0.028, +0.005] | 25/50 |
| Periodic vs frozen, state-space | Gradual | -0.019 [-0.027, -0.012] | 36/50 | -0.011 [-0.020, -0.003] | 31/50 |
| Periodic vs frozen, state-space | No shift | +0.001 [-0.002, +0.004] | 21/50 | +0.002 [-0.002, +0.006] | 25/50 |
| State-space vs ridge AR, both frozen | Abrupt | -0.098 [-0.111, -0.086] | 50/50 | -0.088 [-0.104, -0.072] | 48/50 |
| State-space vs ridge AR, both frozen | Gradual | -0.079 [-0.091, -0.069] | 50/50 | -0.027 [-0.034, -0.020] | 45/50 |
| State-space vs ridge AR, both frozen | No shift | +0.002 [-0.001, +0.005] | 19/50 | +0.002 [-0.000, +0.005] | 18/50 |
| State-space vs ridge AR, both CUSUM | Abrupt | -0.002 [-0.004, +0.001] | 27/50 | -0.019 [-0.024, -0.014] | 45/50 |
| State-space vs ridge AR, both CUSUM | Gradual | -0.001 [-0.003, +0.002] | 28/50 | -0.011 [-0.015, -0.006] | 37/50 |
| State-space vs ridge AR, both CUSUM | No shift | +0.003 [+0.002, +0.005] | 13/50 | +0.004 [+0.001, +0.008] | 20/50 |

### Frozen parameters used (selected on development seeds; see results/dev/tables.md for the selection tables)

alpha = 0.01; ridge CUSUM k = 0.25, h = 8; state-space CUSUM k = 0.25, h = 5; refit budget 9.

CUSUM residual scales (pooled one-step validation residual SD): ridge 0.9996, state-space 0.9995 (state-space validation MAE 0.7984).

### Table 5a. Recovery after the abrupt change, margin 1.1 (primary rule; final seeds 1000-1049)

Recovery = hours after hour 1200 at which the 50-h rolling MAE starts a run of 25 consecutive hours below 0.878 (1.1 x the development validation MAE); the search starts at the first fully post-change window (hour 1249), so the minimum is 49. Censored = no such run before hour 1999; censored runs count as +inf, so the median is still defined while fewer than half are censored.

| Model · policy | Median recovery, h [95% CI] | Censored | Earlier than periodic (same model) / tied / later |
|---|---|---|---|
| Ridge AR · Frozen | 246 [203, 318] | 6/50 | 8 / 6 / 36 |
| Ridge AR · Periodic | 132 [119, 143] | 0/50 |  |
| Ridge AR · CUSUM-triggered | 84 [75, 95] | 0/50 | 36 / 9 / 5 |
| State-space · Frozen | 84 [60, 154] | 0/50 | 17 / 8 / 25 |
| State-space · Periodic | 101 [81, 125] | 0/50 |  |
| State-space · CUSUM-triggered | 67 [51, 80] | 0/50 | 30 / 12 / 8 |
| Persistence (reference) | 87 [75, 105] | 0/50 | 29 / 9 / 12 |

### Table 5b. Recovery after the abrupt change, margin 1.2 (secondary margin; final seeds 1000-1049)

Recovery = hours after hour 1200 at which the 50-h rolling MAE starts a run of 25 consecutive hours below 0.958 (1.2 x the development validation MAE); the search starts at the first fully post-change window (hour 1249), so the minimum is 49. Censored = no such run before hour 1999; censored runs count as +inf, so the median is still defined while fewer than half are censored.

| Model · policy | Median recovery, h [95% CI] | Censored | Earlier than periodic (same model) / tied / later |
|---|---|---|---|
| Ridge AR · Frozen | 102 [51, 143] | 1/50 | 12 / 14 / 24 |
| Ridge AR · Periodic | 105 [82, 125] | 0/50 |  |
| Ridge AR · CUSUM-triggered | 55 [49, 75] | 0/50 | 36 / 12 / 2 |
| State-space · Frozen | 51 [49, 74] | 0/50 | 14 / 18 / 18 |
| State-space · Periodic | 67 [49, 80] | 0/50 |  |
| State-space · CUSUM-triggered | 49 [49, 49] | 0/50 | 25 / 23 / 2 |
| Persistence (reference) | 49 [49, 50] | 0/50 | 35 / 13 / 2 |
