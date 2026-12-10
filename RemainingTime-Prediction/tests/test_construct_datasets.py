"""construct_datasets: module-1 outputs, counts and train-only statistics (Task 3)."""
import json
import os

import pandas as pd
import pytest

from conftest import CASE_ID, TS, make_synthetic_log
from create_general_data import construct_datasets

LOG_NAME = 'synth'


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    """Build the synthetic log once; return (log_dir, counts)."""
    root = tmp_path_factory.mktemp('root')
    log_path = root / 'synth.csv'
    make_synthetic_log().to_csv(log_path, index=False)
    counts = construct_datasets(str(log_path), LOG_NAME, root_dir=str(root), plot=True)
    return root / 'results_per_log' / LOG_NAME, counts


def test_writes_all_module1_files(built):
    log_dir, _ = built
    for name in ['split_cases.csv', 'split_meta.json', 'events.pkl', 'prefixes.parquet',
                 f'{LOG_NAME}_preferred_split.png']:
        assert (log_dir / name).is_file(), name


def test_counts_match_files(built):
    log_dir, counts = built
    cases = pd.read_csv(log_dir / 'split_cases.csv')
    prefixes = pd.read_parquet(log_dir / 'prefixes.parquet')
    for split in ['train', 'val', 'test']:
        assert counts[f'n_{split}'] == (cases['split'] == split).sum() > 0
        assert counts[f'{split}_prefixes'] == (prefixes['split'] == split).sum() > 0
    assert set(prefixes['orig_case_id']) <= set(cases['orig_case_id'])


def test_split_cases_are_disjoint_and_ordered(built):
    log_dir, _ = built
    cases = pd.read_csv(log_dir / 'split_cases.csv', parse_dates=['case_start', 'case_end'])
    assert cases['orig_case_id'].is_unique
    by = {s: cases[cases['split'] == s] for s in ['train', 'val', 'test']}
    assert by['train']['case_start'].max() <= by['val']['case_start'].min()
    assert max(by['train']['case_end'].max(), by['val']['case_end'].max()) < by['test']['case_end'].min()
    # Only test cases carry a first-test-event index.
    assert cases.loc[cases['split'] != 'test', 'first_test_event_idx'].isna().all()


def test_meta_and_default_max_days(built):
    log_dir, counts = built
    meta = json.loads((log_dir / 'split_meta.json').read_text())
    log = make_synthetic_log()
    log[TS] = pd.to_datetime(log[TS], utc=True)
    g = log.groupby(CASE_ID)[TS]
    p95 = ((g.max() - g.min()).dt.total_seconds() / 86400).quantile(0.95)
    assert meta['max_days'] == pytest.approx(p95) == pytest.approx(counts['max_days'])
    assert meta['latest_start'] is not None
    assert meta['cat_casefts'] == ['case:Type'] and meta['num_casefts'] == ['case:Budget']
    assert meta['cat_eventfts'] == ['org:resource'] and meta['num_eventfts'] == ['amount']


def test_norm_factor_is_max_train_duration(built):
    log_dir, counts = built
    cases = pd.read_csv(log_dir / 'split_cases.csv', parse_dates=['case_start', 'case_end'])
    tr = cases[cases['split'] == 'train']
    expected = ((tr['case_end'] - tr['case_start']).dt.total_seconds() / 86400).max()
    assert counts['norm_factor_days'] == pytest.approx(expected)


def test_norm_factor_ignores_test_cases(tmp_path):
    """Shortening a test case leaves the normalization factor unchanged."""
    log = make_synthetic_log()
    kw = dict(plot=False, max_days=10.0)

    def build(df, sub):
        root = tmp_path / sub
        root.mkdir()
        df.to_csv(root / 'l.csv', index=False)
        counts = construct_datasets(str(root / 'l.csv'), 'l', root_dir=str(root), **kw)
        return counts, pd.read_csv(root / 'results_per_log' / 'l' / 'split_cases.csv')

    counts_a, cases_a = build(log, 'a')
    ts = pd.to_datetime(log[TS], utc=True)
    log_end = ts.max()
    test_ids = cases_a.loc[(cases_a['split'] == 'test') & (cases_a['n_events'] >= 4), 'orig_case_id']
    victim = next(c for c in test_ids if ts[log[CASE_ID] == c].max() < log_end)
    last_row = ts[log[CASE_ID] == victim].idxmax()
    counts_b, cases_b = build(log.drop(index=last_row), 'b')

    assert set(cases_a.loc[cases_a['split'] == 'train', 'orig_case_id']) == \
        set(cases_b.loc[cases_b['split'] == 'train', 'orig_case_id'])
    assert counts_a['norm_factor_days'] == counts_b['norm_factor_days']


def test_outputs_land_in_root_dir_not_cwd(tmp_path, monkeypatch):
    cwd = tmp_path / 'cwd'
    root = tmp_path / 'root'
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    make_synthetic_log().to_csv(tmp_path / 'x.csv', index=False)
    construct_datasets(str(tmp_path / 'x.csv'), 'x', root_dir=str(root), plot=False)
    assert (root / 'results_per_log' / 'x' / 'prefixes.parquet').is_file()
    assert not os.listdir(cwd)
