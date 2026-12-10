"""Split invariants for the copied Weytjens & De Weerdt functions (Task 2).

Ported from Suffix-Prediction/tests/test_splits.py (case-level checks). The
prefix-level checks (straddling test cases, `latest_start`) live in
test_prefixes.py, because this project builds its own prefix table.
"""
import os
import re

import pandas as pd
import pytest

from conftest import CASE_ID, TS, make_synthetic_log
from Preprocessing.create_benchmarks import limited_duration, remainTimeOrClassifBenchmark
from Preprocessing.splits import split_train_val

TEST_SHARE = 0.2
VAL_SHARE = 0.2
LOG_NAME = 'synth'
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _durations_days(df):
    g = df.groupby(CASE_ID)[TS]
    return (g.max() - g.min()).dt.total_seconds() / 86400


@pytest.fixture
def log():
    df = make_synthetic_log()
    df[TS] = pd.to_datetime(df[TS], utc=True)
    return df


@pytest.fixture
def max_days(log):
    return float(_durations_days(log).quantile(0.95))


@pytest.fixture(autouse=True)
def _run_in_tmp(tmp_path, monkeypatch):
    """Every file the functions might write lands in a throwaway directory."""
    monkeypatch.chdir(tmp_path)


def _split(log, max_days, debias_end=True):
    return remainTimeOrClassifBenchmark(
        log.copy(), LOG_NAME, None, None, None, max_days, TEST_SHARE,
        CASE_ID, TS, mode='preferred', debias_end=debias_end)


# ---------------------------------------------------------------------------
# limited_duration
# ---------------------------------------------------------------------------

def test_limited_duration_removes_long_cases(log, max_days):
    out, _ = limited_duration(log.copy(), max_days, CASE_ID, TS, debias_end=False)
    assert (_durations_days(out) <= max_days * (1 + 1e-9)).all()
    assert not out[CASE_ID].str.startswith('long_').any()


def test_debias_end_removes_cases_starting_after_latest_start(log, max_days):
    out, latest_start = limited_duration(log.copy(), max_days, CASE_ID, TS, debias_end=True)
    starts = out.groupby(CASE_ID)[TS].min()
    assert (starts <= latest_start).all()
    assert not out[CASE_ID].str.startswith('incomplete_').any()


def test_debias_end_off_keeps_incomplete_cases(log, max_days):
    out, latest_start = limited_duration(log.copy(), max_days, CASE_ID, TS, debias_end=False)
    assert latest_start is None
    assert out[CASE_ID].str.startswith('incomplete_').any()


# ---------------------------------------------------------------------------
# Case-level train/val/test split
# ---------------------------------------------------------------------------

def test_preferred_split_train_cases_end_before_test_cases_end(log, max_days):
    df_train, df_test, _, _ = _split(log, max_days)
    train_ends = df_train.groupby(CASE_ID)[TS].max()
    test_ends = df_test.groupby(CASE_ID)[TS].max()
    assert set(train_ends.index).isdisjoint(test_ends.index)
    assert train_ends.max() < test_ends.min()


def test_straddling_test_cases_have_first_test_event_index(log, max_days):
    df_train, df_test, first_prefix_dict, _ = _split(log, max_days)
    starts = df_test.groupby(CASE_ID)[TS].min()
    split_time = starts[~starts.index.isin(first_prefix_dict)].min()
    for cid, idx in first_prefix_dict.items():
        ts = df_test.loc[df_test[CASE_ID] == cid, TS].sort_values().reset_index(drop=True)
        assert ts.iloc[0] < split_time            # starts before the split point
        assert ts.iloc[idx] > split_time          # first event after it
        assert (ts.iloc[:idx] <= split_time).all()


def test_val_split_is_latest_starting_share_and_disjoint(log, max_days):
    df_train, _, _, _ = _split(log, max_days)
    train, val = split_train_val(df_train, VAL_SHARE, CASE_ID, TS)
    tr, va = set(train[CASE_ID]), set(val[CASE_ID])
    assert tr and va and tr.isdisjoint(va)
    assert tr | va == set(df_train[CASE_ID])
    assert len(va) == len(tr | va) - int(len(tr | va) * (1 - VAL_SHARE))
    starts = df_train.groupby(CASE_ID)[TS].min()
    assert starts[list(tr)].max() <= starts[list(va)].min()


def test_split_writes_no_files(log, max_days, tmp_path):
    _split(log, max_days)
    assert not list(tmp_path.rglob('*'))


# ---------------------------------------------------------------------------
# Independence from the Suffix-Prediction project
# ---------------------------------------------------------------------------

def test_no_import_from_suffix_project():
    """No import statement and no sys.path entry points into Suffix-Prediction
    (provenance comments naming it are fine)."""
    patterns = [re.compile(r'^\s*(import|from)\s+\S*suffix', re.IGNORECASE | re.MULTILINE),
                re.compile(r'sys\.path\.\w+\(.*Suffix', re.MULTILINE)]
    offenders = []
    for root, dirs, files in os.walk(PROJECT_DIR):
        dirs[:] = [d for d in dirs if d not in ('results_per_log', 'Logs', '__pycache__')]
        for f in files:
            if f.endswith('.py'):
                path = os.path.join(root, f)
                with open(path, encoding='utf-8', errors='ignore') as fh:
                    text = fh.read()
                if any(p.search(text) for p in patterns):
                    offenders.append(os.path.relpath(path, PROJECT_DIR))
    assert offenders == []
