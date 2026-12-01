## Air Quality development rehearsal (validation hours 5614-7484, 2004-10-30 16:00:00 to 2005-01-16 14:00:00)

Target PT08.S1(CO); 1-h ahead; lags [1, 2, 3, 24]; trailing 720-h fit window; periodic every 168 h = 11 refits; CUSUM budget 11. Criterion: validation MAE over the observed targets of hours 5614..7484; ties -> fewer refits, then larger h. Scored validation targets: 1739. Development data only.

### Ridge alpha (frozen model, validation MAE)

| alpha | val_mae | n_scored |
|---|---|---|
| 0.01 | 74.819 | 1739.0 |
| 0.1 | 74.819 | 1739.0 |
| 1.0 | 74.819 | 1739.0 |
| 10.0 | 74.819 | 1739.0 |
| 100.0 | 74.819 | 1739.0 |

Selected alpha = 0.01. CUSUM scales at the initial fit: ridge 101.31, state-space 74.06 (sensor units).

### Ridge AR (baseline model): validation MAE by policy and CUSUM setting

| policy | k | h | val_mae | n_refits | n_alarms | selected |
|---|---|---|---|---|---|---|
| cusum | 0.5 | 5.0 | 70.987 | 10 | 10.0 | yes |
| cusum | 1.0 | 3.0 | 71.065 | 6 | 6.0 |  |
| cusum | 0.25 | 8.0 | 71.077 | 10 | 10.0 |  |
| cusum | 0.25 | 12.0 | 71.102 | 6 | 6.0 |  |
| cusum | 0.5 | 8.0 | 71.226 | 4 | 4.0 |  |
| periodic |  |  | 71.379 | 11 |  |  |
| cusum | 0.25 | 5.0 | 71.424 | 11 | 33.0 |  |
| cusum | 0.5 | 12.0 | 71.68 | 1 | 1.0 |  |
| cusum | 0.5 | 3.0 | 71.797 | 11 | 41.0 |  |
| cusum | 1.0 | 5.0 | 72.176 | 1 | 1.0 |  |
| cusum | 0.25 | 3.0 | 73.093 | 11 | 112.0 |  |
| cusum | 1.0 | 8.0 | 73.215 | 1 | 1.0 |  |
| frozen |  |  | 74.819 | 0 |  |  |
| cusum | 1.0 | 12.0 | 74.819 | 0 | 0.0 |  |

Selected CUSUM: k = 0.5, h = 5.

### State-space model (moving level): validation MAE by policy and CUSUM setting

| policy | k | h | val_mae | n_refits | n_alarms | selected |
|---|---|---|---|---|---|---|
| ss_periodic |  |  | 67.96 | 11 |  |  |
| ss_cusum | 0.25 | 8.0 | 68.127 | 11 | 21.0 | yes |
| ss_cusum | 0.5 | 5.0 | 68.159 | 11 | 25.0 |  |
| ss_cusum | 1.0 | 5.0 | 68.168 | 6 | 6.0 |  |
| ss_cusum | 0.5 | 8.0 | 68.183 | 5 | 5.0 |  |
| ss_cusum | 1.0 | 3.0 | 68.207 | 11 | 28.0 |  |
| ss_cusum | 0.25 | 5.0 | 68.208 | 11 | 57.0 |  |
| ss_cusum | 0.25 | 12.0 | 68.252 | 2 | 2.0 |  |
| ss_cusum | 0.5 | 3.0 | 68.416 | 11 | 84.0 |  |
| ss_cusum | 0.25 | 3.0 | 68.714 | 11 | 167.0 |  |
| ss_frozen |  |  | 69.145 | 0 |  |  |
| ss_cusum | 0.5 | 12.0 | 69.145 | 0 | 0.0 |  |
| ss_cusum | 1.0 | 8.0 | 69.145 | 0 | 0.0 |  |
| ss_cusum | 1.0 | 12.0 | 69.145 | 0 | 0.0 |  |

Selected CUSUM: k = 0.25, h = 8.

### Naive references (validation MAE)

| policy | val_mae |
|---|---|
| persistence | 72.64 |
| seasonal_naive | 173.513 |
