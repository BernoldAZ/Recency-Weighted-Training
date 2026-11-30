"""Shared pytest fixtures: small synthetic event logs with known structure.

Every test builds its logs here, so no real event log is needed. The log
spans one year and contains:

- regular cases with 3-8 events, lasting a few days;
- a few very long cases (outliers in duration), which the p95 `max_days`
  filter should remove;
- a few incomplete cases at the end of the log (they start shortly before
  the last timestamp and are cut off), which Weytjens' end-of-log
  debiasing should remove.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

# Make the modules in Suffix-Prediction/ importable from the tests.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CASE_ID = 'case:concept:name'
ACT = 'concept:name'
TS = 'time:timestamp'

LOG_START = pd.Timestamp('2020-01-01', tz='UTC')
LOG_DAYS = 365


def make_synthetic_log(n_cases=150, n_long=4, n_incomplete=4, seed=0):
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
    seed : int
        Random seed.

    Returns
    -------
    log : pd.DataFrame
        Columns: case id, activity, timestamp (UTC), 'case:Type'
        (categorical case feature), 'org:resource' (categorical event
        feature), 'amount' (numeric event feature).
    """
    rng = np.random.default_rng(seed)
    activities = ['A', 'B', 'C', 'D', 'E']
    rows = []

    def add_case(cid, start, n_events, mean_gap_hours):
        case_type = rng.choice(['gold', 'silver'])
        ts = start
        for _ in range(n_events):
            rows.append({CASE_ID: cid,
                         ACT: rng.choice(activities),
                         TS: ts,
                         'case:Type': case_type,
                         'org:resource': rng.choice(['r1', 'r2', 'r3']),
                         'amount': float(rng.integers(1, 100))})
            ts = ts + pd.Timedelta(hours=float(rng.exponential(mean_gap_hours)) + 0.1)

    regular_starts = np.sort(rng.uniform(0, LOG_DAYS - 30, n_cases))
    for i, d in enumerate(regular_starts):
        add_case(f'case_{i:04d}', LOG_START + pd.Timedelta(days=float(d)),
                 int(rng.integers(3, 9)), mean_gap_hours=12)

    for i in range(n_long):
        d = float(rng.uniform(30, 200))
        add_case(f'long_{i}', LOG_START + pd.Timedelta(days=d),
                 n_events=4, mean_gap_hours=24 * 20)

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
