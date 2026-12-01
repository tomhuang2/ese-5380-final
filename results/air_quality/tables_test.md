## Air Quality reserved test period (hours 7485-9356, 2005-01-16 15:00:00 to 2005-04-04 14:00:00)

Run once with the frozen development parameters (alpha 0.01; ridge CUSUM k 0.5, h 5; state-space CUSUM k 0.25, h 8). Refit budget 11 (weekly periodic). CUSUM scales at the test initial fit: ridge 86.06, state-space 64.16. Scored targets: 1786 of 1872 hours (missing targets are not scored). MAE in PT08.S1(CO) sensor units. Intervals: circular moving-block bootstrap, 168-h blocks, 10000 resamples. Skill = 1 - MAE / reference MAE (Ch. 7).

### MAE, refits and skill

| Model · policy | Refits | MAE [95% block-bootstrap CI] | Skill vs persistence | Skill vs seasonal naive |
|---|---|---|---|---|
| Ridge AR · Frozen | 0 | 60.2 [54.3, 66.0] | 0.072 [0.028, 0.108] | 0.577 [0.482, 0.648] |
| Ridge AR · Periodic | 11 | 60.2 [54.7, 65.5] | 0.072 [0.019, 0.118] | 0.577 [0.488, 0.646] |
| Ridge AR · CUSUM-triggered | 8 | 60.6 [55.0, 66.0] | 0.066 [0.013, 0.112] | 0.574 [0.483, 0.645] |
| State-space · Frozen | 0 | 57.9 [51.8, 63.6] | 0.109 [0.064, 0.148] | 0.594 [0.505, 0.662] |
| State-space · Periodic | 11 | 57.8 [51.8, 63.3] | 0.110 [0.060, 0.155] | 0.594 [0.509, 0.661] |
| State-space · CUSUM-triggered | 11 | 58.0 [51.9, 63.8] | 0.106 [0.059, 0.146] | 0.592 [0.504, 0.661] |
| Persistence (reference) | 0 | 64.9 [57.3, 72.4] | 0.000 [0.000, 0.000] | 0.544 [0.423, 0.637] |
| Seasonal naive (reference) | 0 | 142.4 [115.9, 176.7] | -1.193 [-1.758, -0.734] | 0.000 [0.000, 0.000] |

### Paired differences on the same test hours (negative = first is better)

| Comparison (first minus second) | Mean |error| difference [95% CI] | Full weeks better |
|---|---|---|
| CUSUM vs periodic, ridge AR (main question) | +0.41 [-0.22, +1.13] | 5/11 |
| CUSUM vs periodic, state-space | +0.29 [-0.29, +0.94] | 5/11 |
| Periodic vs frozen, ridge AR | -0.01 [-1.06, +0.80] | 2/11 |
| Periodic vs frozen, state-space | -0.11 [-0.82, +0.47] | 3/11 |
| State-space vs ridge AR, both frozen | -2.38 [-3.57, -1.09] | 9/11 |
| State-space vs ridge AR, both CUSUM | -2.60 [-4.34, -0.96] | 8/11 |

CUSUM refit times (suspected changes): Ridge AR · CUSUM-triggered: 2005-01-17 18:00;2005-01-18 16:00;2005-01-21 20:00;2005-02-11 21:00;2005-02-12 17:00;2005-03-21 09:00;2005-03-31 23:00;2005-04-04 10:00; State-space · CUSUM-triggered: 2005-01-17 18:00;2005-01-18 00:00;2005-01-18 16:00;2005-01-18 22:00;2005-01-20 10:00;2005-01-22 15:00;2005-01-31 19:00;2005-02-03 18:00;2005-02-04 02:00;2005-02-11 21:00;2005-02-12 03:00
