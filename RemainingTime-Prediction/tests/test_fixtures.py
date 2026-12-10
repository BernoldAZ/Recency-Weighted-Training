"""Sanity checks on the synthetic event log used by all other tests."""
import pandas as pd

from conftest import (ACT, CASE_ID, LATE_DAY, LOG_START, TEST_ONLY_ACT,
                      TEST_ONLY_RESOURCE, TS, make_synthetic_log)


def test_synthetic_log_has_expected_cases():
    log = make_synthetic_log(n_cases=150, n_long=4, n_incomplete=4, n_short=6)
    ids = log[CASE_ID].unique()
    assert sum(i.startswith('case_') for i in ids) == 150
    assert sum(i.startswith('long_') for i in ids) == 4
    assert sum(i.startswith('incomplete_') for i in ids) == 4
    assert sum(i.startswith('short_') for i in ids) == 6


def test_short_cases_have_fewer_than_three_events():
    log = make_synthetic_log()
    sizes = log.groupby(CASE_ID).size()
    assert (sizes[sizes.index.str.startswith('short_')] < 3).all()


def test_long_cases_are_duration_outliers():
    log = make_synthetic_log()
    dur = log.groupby(CASE_ID)[TS].agg(lambda s: (s.max() - s.min()).days)
    p95 = dur.quantile(0.95)
    long_dur = dur[dur.index.str.startswith('long_')]
    assert (long_dur > p95).all()


def test_incomplete_cases_start_close_to_log_end():
    log = make_synthetic_log()
    starts = log.groupby(CASE_ID)[TS].min()
    log_end = log[TS].max()
    inc = starts[starts.index.str.startswith('incomplete_')]
    assert ((log_end - inc) <= pd.Timedelta(days=2)).all()


def test_test_only_values_occur_only_in_late_cases():
    log = make_synthetic_log()
    starts = log.groupby(CASE_ID)[TS].min()
    late = set(starts[starts >= LOG_START + pd.Timedelta(days=LATE_DAY)].index)
    z_cases = set(log.loc[log[ACT] == TEST_ONLY_ACT, CASE_ID])
    r9_cases = set(log.loc[log['org:resource'] == TEST_ONLY_RESOURCE, CASE_ID])
    assert z_cases and z_cases <= late
    assert r9_cases == z_cases


def test_csv_fixture_roundtrip(synthetic_log_csv):
    df = pd.read_csv(synthetic_log_csv)
    assert {CASE_ID, ACT, TS, 'case:Type', 'case:Budget', 'org:resource', 'amount'} <= set(df.columns)
