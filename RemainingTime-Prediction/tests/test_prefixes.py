"""The shared prefix table: prefix rule, Weytjens test rules, targets (Task 3)."""
import json

import pandas as pd
import pytest

from conftest import CASE_ID, TS, make_synthetic_log
from create_general_data import construct_datasets
from rt_encoding.prefixes import build_prefix_table

LOG_NAME = 'synth'


@pytest.fixture(scope='module')
def built(tmp_path_factory):
    """Build the synthetic log once; return (prefixes, events, cases, meta)."""
    root = tmp_path_factory.mktemp('root')
    make_synthetic_log().to_csv(root / 'synth.csv', index=False)
    construct_datasets(str(root / 'synth.csv'), LOG_NAME, root_dir=str(root), plot=False)
    d = root / 'results_per_log' / LOG_NAME
    meta = json.loads((d / 'split_meta.json').read_text())
    return (pd.read_parquet(d / 'prefixes.parquet'), pd.read_pickle(d / 'events.pkl'),
            pd.read_csv(d / 'split_cases.csv'), meta)


# ---------------------------------------------------------------------------
# On the real pipeline output
# ---------------------------------------------------------------------------

def test_prefix_lengths_are_2_to_n_minus_1(built):
    prefixes, _, cases, _ = built
    assert (prefixes['prefix_len'] >= 2).all()
    assert (prefixes['prefix_len'] <= prefixes['case_len'] - 1).all()
    short = cases.loc[cases['n_events'] < 3, 'orig_case_id']
    assert len(short) > 0
    assert not prefixes['orig_case_id'].isin(short).any()


def test_train_and_val_keep_every_prefix(built):
    prefixes, _, cases, _ = built
    for split in ['train', 'val']:
        n = cases.loc[cases['split'] == split, 'n_events']
        assert (prefixes['split'] == split).sum() == (n - 2).clip(lower=0).sum()


def test_test_prefixes_follow_weytjens_rules(built):
    prefixes, events, _, meta = built
    split_time = pd.Timestamp(meta['split_time'])
    latest_start = pd.Timestamp(meta['latest_start'])
    test = prefixes[prefixes['split'] == 'test']
    assert len(test) > 0
    # End debiasing: no test prefix ends after latest_start.
    assert (test['prefix_end_time'] <= latest_start).all()
    # Start debiasing: every test prefix holds an event at/after the split point
    # (its last event is the latest one).
    assert (test['prefix_end_time'] >= split_time).all()
    # And the train/val cases have all ended before the split point.
    tv_end = events.loc[events['split'] != 'test', TS].max()
    assert (test['prefix_end_time'] > tv_end).all()


def test_targets_are_remaining_days(built):
    prefixes, events, _, _ = built
    ev = events.copy()
    ev['k'] = ev.groupby(CASE_ID).cumcount() + 1
    end = ev.groupby(CASE_ID)[TS].max()
    merged = prefixes.merge(ev[[CASE_ID, 'k', TS]], left_on=['orig_case_id', 'prefix_len'],
                            right_on=[CASE_ID, 'k'], how='left')
    assert merged[TS].notna().all()
    assert (merged[TS] == merged['prefix_end_time']).all()
    expected = (merged['orig_case_id'].map(end) - merged[TS]).dt.total_seconds() / 86400
    assert merged['y_days'].to_numpy() == pytest.approx(expected.to_numpy())
    assert (prefixes['y_days'] >= 0).all()


def test_ordered_by_split(built):
    prefixes, _, _, _ = built
    codes = prefixes['split'].map({'train': 0, 'val': 1, 'test': 2})
    assert codes.is_monotonic_increasing


# ---------------------------------------------------------------------------
# On a hand-made table
# ---------------------------------------------------------------------------

def _events(rows):
    """rows: (case, split, day)."""
    t0 = pd.Timestamp('2021-01-01', tz='UTC')
    return pd.DataFrame([{'cid': c, 'ts': t0 + pd.Timedelta(days=d), 'split': s}
                         for c, s, d in rows])


def test_hand_made_rules():
    ev = _events([
        ('a', 'train', 0), ('a', 'train', 1), ('a', 'train', 2), ('a', 'train', 4),  # 4 events
        ('b', 'train', 0), ('b', 'train', 1),                                       # 2 events
        ('c', 'test', 3), ('c', 'test', 5), ('c', 'test', 11), ('c', 'test', 12),
        ('c', 'test', 13),                                                          # straddles
        ('d', 'test', 10), ('d', 'test', 11), ('d', 'test', 30), ('d', 'test', 31),  # ends late
    ])
    out = build_prefix_table(ev, 'cid', 'ts', first_prefix_dict={'c': 2},
                             latest_start=pd.Timestamp('2021-01-20', tz='UTC'))
    got = {(r.orig_case_id, r.prefix_len): r.y_days for r in out.itertuples()}
    assert got == {
        ('a', 2): 3.0, ('a', 3): 2.0,          # train: lengths 2..n-1
        # 'b' has 2 events -> no prefix
        ('c', 3): 2.0, ('c', 4): 1.0,          # c: length 2 holds no post-split event
        ('d', 2): 20.0,                         # d: length 3 ends on day 30 > latest_start
    }
