"""Split invariants for the Weytjens & De Weerdt procedure (Task 2).

Case-level checks call `remainTimeOrClassifBenchmark` directly; pair-level
checks run `main_dataframe_pipeline` (prefix-suffix dataframes, before
tensor creation).
"""
import os

import numpy as np
import pandas as pd
import pytest

from conftest import CASE_ID, ACT, TS, make_synthetic_log
from Preprocessing.create_benchmarks import limited_duration, remainTimeOrClassifBenchmark
from Preprocessing.dataframes_pipeline import main_dataframe_pipeline

TEST_SHARE = 0.2
VAL_SHARE = 0.2
LOG_NAME = 'synth'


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
    """Every file the pipeline writes lands in a throwaway directory."""
    monkeypatch.chdir(tmp_path)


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
# Case-level train/test split
# ---------------------------------------------------------------------------

def test_preferred_split_train_cases_end_before_test_starts(log, max_days):
    df_train, df_test, _, _ = remainTimeOrClassifBenchmark(
        log.copy(), LOG_NAME, None, None, None, max_days, TEST_SHARE,
        CASE_ID, TS, mode='preferred', debias_end=True)
    train_ends = df_train.groupby(CASE_ID)[TS].max()
    test_ends = df_test.groupby(CASE_ID)[TS].max()
    assert set(train_ends.index).isdisjoint(test_ends.index)
    # Every training case ended before every test case ended.
    assert train_ends.max() < test_ends.min()


def test_split_writes_no_csv(log, max_days, tmp_path):
    remainTimeOrClassifBenchmark(
        log.copy(), LOG_NAME, None, None, None, max_days, TEST_SHARE,
        CASE_ID, TS, mode='preferred', debias_end=True)
    assert not list(tmp_path.rglob('*.csv'))


# ---------------------------------------------------------------------------
# Pair-level checks on the full dataframe pipeline
# ---------------------------------------------------------------------------

def _run_pipeline(log, max_days, debias_end=True):
    return main_dataframe_pipeline(
        log.copy(), LOG_NAME, start_date=None, start_before_date=None,
        end_date=None, max_days=max_days, test_len_share=TEST_SHARE,
        val_len_share=VAL_SHARE, window_size=10, log_transformed=False,
        mode='preferred', case_id=CASE_ID, act_label=ACT, timestamp=TS,
        cat_casefts=['case:Type'], num_casefts=[],
        cat_eventfts=['org:resource'], num_eventfts=['amount'],
        outcome=None, debias_end=debias_end)


def _case_ids(pref_suff):
    return set(pref_suff[0]['orig_case_id'].unique())


def _prefix_last_ts(pref_suff):
    return pref_suff[0].groupby(CASE_ID)[TS].max()


def test_pipeline_train_val_test_disjoint_and_ordered(log, max_days):
    train, val, test = _run_pipeline(log, max_days)[:3]
    tr, va, te = _case_ids(train), _case_ids(val), _case_ids(test)
    assert tr and va and te
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)

    starts = log.groupby(CASE_ID)[TS].min()
    # Validation = latest-starting training cases.
    assert starts[list(tr)].max() <= starts[list(va)].min()


def test_pipeline_test_prefixes_within_debiased_window(log, max_days):
    train, val, test = _run_pipeline(log, max_days)[:3]
    _, latest_start = limited_duration(log.copy(), max_days, CASE_ID, TS, debias_end=True)

    ends = log.groupby(CASE_ID)[TS].max()
    train_val_end = ends[list(_case_ids(train) | _case_ids(val))].max()
    last_ts = _prefix_last_ts(test)

    # End debiasing: no test prefix ends after latest_start.
    assert (last_ts <= latest_start).all()
    # Start debiasing (preferred mode): every test prefix contains at least
    # one event after all training/validation cases have ended.
    assert (last_ts > train_val_end).all()


def test_pipeline_debias_end_off_keeps_late_test_prefixes(log, max_days):
    test_on = _run_pipeline(log, max_days, debias_end=True)[2]
    test_off = _run_pipeline(log, max_days, debias_end=False)[2]
    assert len(_prefix_last_ts(test_off)) > len(_prefix_last_ts(test_on))


def test_pipeline_outputs_under_results_per_log(log, max_days, tmp_path):
    _run_pipeline(log, max_days)
    out_dir = tmp_path / 'results_per_log' / LOG_NAME
    assert (out_dir / f'{LOG_NAME}_cardin_dict.pkl').is_file()
    assert (out_dir / f'{LOG_NAME}_num_cols_dict.pkl').is_file()
    assert not (tmp_path / LOG_NAME).exists()
    assert not list(tmp_path.rglob('*.csv'))
