"""Sanity checks on the synthetic event log used by all other tests."""
import pandas as pd

from conftest import CASE_ID, TS, make_synthetic_log


def test_synthetic_log_has_expected_cases():
    log = make_synthetic_log(n_cases=150, n_long=4, n_incomplete=4)
    ids = log[CASE_ID].unique()
    assert sum(i.startswith('case_') for i in ids) == 150
    assert sum(i.startswith('long_') for i in ids) == 4
    assert sum(i.startswith('incomplete_') for i in ids) == 4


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


def test_csv_fixture_roundtrip(synthetic_log_csv):
    df = pd.read_csv(synthetic_log_csv)
    assert {CASE_ID, 'concept:name', TS, 'case:Type', 'org:resource', 'amount'} <= set(df.columns)
