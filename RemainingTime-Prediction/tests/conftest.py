"""Shared pytest fixtures: small synthetic event logs with known structure.

Copied from Suffix-Prediction/tests/conftest.py and extended for the
remaining-time project. Every test builds its logs here, so no real event log
is needed. The log spans one year and contains:

- regular cases with 3-8 events, lasting a few days;
- a few very short cases (1-2 events), which give no remaining-time prefix
  (prefix lengths 2 ... n-1);
- a few very long cases (outliers in duration), which the p95 `max_days`
  filter should remove;
- a few incomplete cases at the end of the log (they start shortly before
  the last timestamp and are cut off), which Weytjens' end-of-log
  debiasing should remove;
- late regular cases (start >= day LATE_DAY) whose first event is the
  activity 'Z' performed by resource 'r9'. Neither value occurs earlier, so
  both only exist in the test set (used by the leakage tests).
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

# Make the modules in RemainingTime-Prediction/ importable from the tests.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Same CPU thread cap as run_all_chunks.py (torch's one-thread-per-core
# default is ~100x slower for these small models on CPU).
os.environ.setdefault('OMP_NUM_THREADS', '4')
torch.set_num_threads(int(os.environ['OMP_NUM_THREADS']))

CASE_ID = 'case:concept:name'
ACT = 'concept:name'
TS = 'time:timestamp'

LOG_START = pd.Timestamp('2020-01-01', tz='UTC')
LOG_DAYS = 365
LATE_DAY = 320          # regular cases starting after this day get 'Z' / 'r9'
TEST_ONLY_ACT = 'Z'
TEST_ONLY_RESOURCE = 'r9'


def make_synthetic_log(n_cases=150, n_long=4, n_incomplete=4, n_short=6, seed=0):
    """Build a synthetic event log as a pandas DataFrame.

    Parameters
    ----------
    n_cases : int
        Number of regular cases. Their start times are spread uniformly over
        the first `LOG_DAYS - 30` days, and each lasts at most ~8 days.
    n_long : int
        Number of extra cases lasting ~60 days (duration outliers).
    n_incomplete : int
        Number of extra cases that start in the last 2 days of the log and
        are truncated at the log end (incomplete cases).
    n_short : int
        Number of extra cases with 1 or 2 events, spread over the log.
    seed : int
        Random seed.

    Returns
    -------
    log : pd.DataFrame
        Columns: case id, activity, timestamp (UTC), 'case:Type'
        (categorical case feature), 'case:Budget' (numeric case feature),
        'org:resource' (categorical event feature), 'amount' (numeric
        event feature).
    """
    rng = np.random.default_rng(seed)
    activities = ['A', 'B', 'C', 'D', 'E']
    rows = []

    def add_case(cid, start, n_events, mean_gap_hours, late=False):
        case_type = rng.choice(['gold', 'silver'])
        budget = float(rng.integers(100, 1000))
        ts = start
        for k in range(n_events):
            first_late = late and k == 0
            rows.append({CASE_ID: cid,
                         ACT: TEST_ONLY_ACT if first_late else rng.choice(activities),
                         TS: ts,
                         'case:Type': case_type,
                         'case:Budget': budget,
                         'org:resource': TEST_ONLY_RESOURCE if first_late
                         else rng.choice(['r1', 'r2', 'r3']),
                         'amount': float(rng.integers(1, 100))})
            ts = ts + pd.Timedelta(hours=float(rng.exponential(mean_gap_hours)) + 0.1)

    regular_starts = np.sort(rng.uniform(0, LOG_DAYS - 30, n_cases))
    for i, d in enumerate(regular_starts):
        add_case(f'case_{i:04d}', LOG_START + pd.Timedelta(days=float(d)),
                 int(rng.integers(3, 9)), mean_gap_hours=12, late=d >= LATE_DAY)

    for i in range(n_long):
        d = float(rng.uniform(30, 200))
        add_case(f'long_{i}', LOG_START + pd.Timedelta(days=d),
                 n_events=4, mean_gap_hours=24 * 20)

    for i in range(n_short):
        d = float(rng.uniform(10, LOG_DAYS - 40))
        add_case(f'short_{i}', LOG_START + pd.Timedelta(days=d),
                 n_events=1 + i % 2, mean_gap_hours=12)

    log = pd.DataFrame(rows)
    log_end = log[TS].max()

    # Incomplete cases: start just before the log end, events after the
    # end are cut off (as if the log was extracted mid-execution).
    for i in range(n_incomplete):
        start = log_end - pd.Timedelta(days=float(rng.uniform(0.5, 2)))
        n_before = len(rows)
        add_case(f'incomplete_{i}', start, n_events=6, mean_gap_hours=24)
        del_idx = [j for j in range(n_before, len(rows)) if rows[j][TS] > log_end]
        for j in reversed(del_idx):
            del rows[j]

    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_log():
    """Synthetic event log as a DataFrame."""
    return make_synthetic_log()


@pytest.fixture
def synthetic_log_csv(tmp_path):
    """Synthetic event log written to a CSV file; returns its path."""
    path = tmp_path / 'synthetic.csv'
    make_synthetic_log().to_csv(path, index=False)
    return str(path)
