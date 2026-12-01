"""Shared experiment constants.

Every index in this project is a **0-based hour index** into a series of
``N_OBS`` hourly observations.  Segment boundaries below are inclusive.
"""

N_OBS = 2000

# Chronological segments (inclusive bounds, 0-based).
TRAIN_START, TRAIN_END = 0, 499       # initial training segment (500 h)
VAL_START, VAL_END = 500, 999         # chronological validation segment (500 h)
TEST_START, TEST_END = 1000, 1999     # final test segment (1000 h) - reserved

# Regime change (first hour whose mean differs from the initial regime).
CHANGE_INDEX = 1200
SHIFT_SIZE = 2.0
RAMP_LENGTH = 200                     # gradual condition: hours to reach SHIFT_SIZE

# AR(1) process.
PHI = 0.7
SIGMA = 1.0

# Shared forecaster.
LAGS = (1, 2, 3, 24)                  # lag k feature for target y[s] is y[s - k]
WINDOW = 200                          # trailing refit window, in observed targets
ALPHA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)

# Policies.
PERIODIC_EVERY = 100                  # refit after every 100 newly scored test hours

# Metrics.
POST_CHANGE_HOURS = 200               # post-change MAE window: [CHANGE_INDEX, CHANGE_INDEX + 200)
ROLLING_HOURS = 50                    # trailing rolling-MAE window
# Recovery threshold = factor x dev-pooled validation MAE (params["val_mae_mean"]), held for 25 consecutive
# hours (see metrics.recovery_hours).  A secondary factor of 1.2 is also computed.
RECOVERY_FACTOR = 1.1                 # primary
RECOVERY_FACTOR_ORIGINAL = 1.2        # secondary, also computed
RECOVERY_FACTORS = {"": RECOVERY_FACTOR, "_f12": RECOVERY_FACTOR_ORIGINAL}   # column suffix -> factor
RECOVERY_CONSECUTIVE = 25
# Recovery is reported for the abrupt condition only: under the gradual ramp the rolling MAE has not yet
# risen when the first fully post-change window closes (hour 1249), so the rule would record a spurious
# immediate "recovery" for every policy.

# Seeds.  Development seeds are used for tuning and all checkpoint results.
# Final seeds are reserved and must not be run until the design is frozen.
DEV_SEEDS = tuple(range(0, 30))
FINAL_SEEDS = tuple(range(1000, 1050))

# CUSUM selection grid, fixed before any CUSUM result was computed.  k and h are chosen by `experiment select-cusum` on development seeds
# only and written to selected_params.json; there is deliberately no default k or h.
CUSUM_K_GRID = (0.25, 0.5, 1.0)
CUSUM_H_GRID = (3.0, 5.0, 8.0, 12.0)

CONDITIONS = ("abrupt", "gradual", "none")
RECOVERY_CONDITIONS = ("abrupt",)

# UCI Air Quality (real data).  Ordered 60/20/20 split of the 9357-hour grid (0-based, inclusive):
# train 0-5613, validation 5614-7484, test 7485-9356.  No change time is known or used.
AQ_TRAIN_FRAC, AQ_VAL_FRAC = 0.6, 0.2
# Protocol approved 2026-11-25: every fit uses the trailing 720 h (30 days, covers the weekly cycle);
# periodic refits weekly, giving 11 refits in the validation rehearsal and in the test; CUSUM capped at
# the same count; selection on the validation period only; the test period is run once.
AQ_WINDOW = 720
AQ_PERIODIC_EVERY = 168
AQ_ROLLING_HOURS = 168                # rolling MAE in Air Quality figures (one week)
AQ_BLOCK_HOURS = 168                  # block length of the moving-block bootstrap (one week)


def aq_split_bounds(n: int) -> tuple[int, int]:
    """Last index of the training and validation segments for a series of length ``n``."""
    return int(AQ_TRAIN_FRAC * n) - 1, int((AQ_TRAIN_FRAC + AQ_VAL_FRAC) * n) - 1
POLICIES = ("frozen", "periodic", "cusum", "persistence")
