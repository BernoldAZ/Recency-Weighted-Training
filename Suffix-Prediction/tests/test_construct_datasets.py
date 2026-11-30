"""construct_datasets: event log file -> tensors + train case index (Task 3)."""
import os
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import CASE_ID, ACT, TS
from create_general_data import _construct_datasets

LOG_NAME = 'synth'


@pytest.fixture
def run(synthetic_log_csv, tmp_path, monkeypatch):
    """Run the full construction once in a temporary working directory."""
    monkeypatch.chdir(tmp_path)
    counts = _construct_datasets(synthetic_log_csv, LOG_NAME, plot=True)
    out_dir = tmp_path / 'results_per_log' / LOG_NAME
    log = pd.read_csv(synthetic_log_csv)
    log[TS] = pd.to_datetime(log[TS], utc=True)
    return counts, out_dir, log


def test_writes_all_outputs(run):
    _, out_dir, _ = run
    for name in ['train_tensordataset.pt', 'val_tensordataset.pt', 'test_tensordataset.pt',
                 'tss_index.txt', 'train_case_index.csv',
                 f'{LOG_NAME}_preferred_split.png',
                 f'{LOG_NAME}_cardin_dict.pkl', f'{LOG_NAME}_cardin_list_prefix.pkl',
                 f'{LOG_NAME}_num_cols_dict.pkl', f'{LOG_NAME}_cat_cols_dict.pkl',
                 f'{LOG_NAME}_train_means_dict.pkl', f'{LOG_NAME}_train_std_dict.pkl']:
        assert (out_dir / name).is_file(), name


def test_tss_index_points_to_ts_start(run):
    _, out_dir, _ = run
    # Auto-detected: 0 numeric case features + 1 numeric event feature ('amount').
    assert (out_dir / 'tss_index.txt').read_text().strip() == '1'


def test_counts_and_default_filters(run):
    counts, out_dir, log = run
    train = torch.load(out_dir / 'train_tensordataset.pt')
    for key in ['n_train', 'train_pairs', 'n_val', 'val_pairs', 'n_test', 'test_pairs',
                'max_days', 'window_size']:
        assert key in counts, key
    assert counts['train_pairs'] == train[0].shape[0]
    assert min(counts['n_train'], counts['n_val'], counts['n_test']) > 0

    g = log.groupby(CASE_ID)[TS]
    durations = (g.max() - g.min()).dt.total_seconds() / 86400
    assert counts['max_days'] == pytest.approx(durations.quantile(0.95))
    assert counts['window_size'] == int(np.percentile(log.groupby(CASE_ID).size(), 98.5))


def test_train_case_index_matches_tensor_rows(run):
    _, out_dir, log = run
    train = torch.load(out_dir / 'train_tensordataset.pt')
    index = pd.read_csv(out_dir / 'train_case_index.csv')
    assert list(index.columns) == ['row', 'orig_case_id', 'case_start']
    assert len(index) == train[0].shape[0]
    assert (index['row'] == np.arange(len(index))).all()

    with open(out_dir / f'{LOG_NAME}_categ_mapping.pkl', 'rb') as f:
        act_to_int = pickle.load(f)[ACT]
    with open(out_dir / f'{LOG_NAME}_cat_cols_dict.pkl', 'rb') as f:
        pref_cat_cols = pickle.load(f)['prefix_df']
    act_tens = train[pref_cat_cols.index(ACT)]          # (N, W), mapped id + 1, 0 = pad
    padding_mask = train[len(pref_cat_cols) + 1]         # (N, W), True = padding
    prefix_len = (~padding_mask).sum(dim=1).numpy()

    log = log.sort_values([CASE_ID, TS], kind='mergesort')
    starts = log.groupby(CASE_ID)[TS].min()
    for cid, rows in index.groupby('orig_case_id')['row']:
        events = log.loc[log[CASE_ID] == cid, ACT].map(act_to_int).to_numpy() + 1
        # Preferred mode: a training case contributes one prefix per event.
        assert sorted(prefix_len[rows]) == list(range(1, len(events) + 1))
        for r in rows:
            k = prefix_len[r]
            assert (act_tens[r, :k].numpy() == events[:k]).all(), (cid, r)
        assert pd.Timestamp(index.loc[rows.iloc[0], 'case_start']) == starts[cid]
