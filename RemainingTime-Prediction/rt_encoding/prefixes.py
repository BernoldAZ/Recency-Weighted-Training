"""The shared prefix table: which (case, prefix length) pairs exist in each
split, and their remaining-time target. Every model encoding iterates over
this table, so all models are trained and evaluated on the same prefixes.

Rules (SPEC Decisions 2 and 3):

- prefix lengths 2 ... n-1 for a case with n events (cases with fewer than 3
  events give no prefix);
- test cases that straddle the split point keep only the prefixes holding at
  least one event after it (Weytjens, `first_prefix_dict`);
- test prefixes ending after `latest_start` are dropped (Weytjens end of
  dataset debiasing).
"""
import numpy as np
import pandas as pd

PREFIX_COLUMNS = ['split', 'orig_case_id', 'prefix_len', 'case_len',
                  'prefix_end_time', 'y_days']


def build_prefix_table(events, case_id, timestamp, first_prefix_dict=None,
                       latest_start=None):
    """Build one row per retained prefix.

    Parameters
    ----------
    events : pd.DataFrame
        Retained events of all splits, with a 'split' column
        ('train' / 'val' / 'test'), sorted chronologically within each case.
    case_id, timestamp : str
        Column names.
    first_prefix_dict : dict or None
        For test cases straddling the split point: case id -> 0-based index
        of the first event after the split point (see `trainTestSplit`).
    latest_start : pd.Timestamp or None
        Test prefixes whose last event is later are dropped. None = no end
        of dataset debiasing.

    Returns
    -------
    prefixes : pd.DataFrame
        Columns `PREFIX_COLUMNS`, ordered by split (train, val, test), then
        by case order in `events`, then by prefix length. `y_days` is the
        remaining time from the prefix's last event to the case end.
    """
    first_prefix_dict = first_prefix_dict or {}
    ev = events[[case_id, timestamp, 'split']].copy()
    ev['evt_idx'] = ev.groupby(case_id, sort=False).cumcount()
    ev['case_len'] = ev.groupby(case_id, sort=False)[case_id].transform('size')
    ev['case_end'] = ev.groupby(case_id, sort=False)[timestamp].transform('max')

    # A prefix of length k ends at event index k-1.
    ev['prefix_len'] = ev['evt_idx'] + 1
    pre = ev[(ev['prefix_len'] >= 2) & (ev['prefix_len'] <= ev['case_len'] - 1)].copy()

    is_test = pre['split'] == 'test'
    if first_prefix_dict:
        min_len = pre[case_id].map(first_prefix_dict).fillna(0) + 1
        pre = pre[~is_test | (pre['prefix_len'] >= min_len)]
        is_test = pre['split'] == 'test'
    if latest_start is not None:
        pre = pre[~is_test | (pre[timestamp] <= latest_start)]

    pre = pre.rename(columns={case_id: 'orig_case_id', timestamp: 'prefix_end_time'})
    pre['y_days'] = (pre['case_end'] - pre['prefix_end_time']).dt.total_seconds() / 86400
    order = pd.Categorical(pre['split'], categories=['train', 'val', 'test'], ordered=True)
    pre = pre.assign(_order=order).sort_values('_order', kind='mergesort')
    return pre[PREFIX_COLUMNS].reset_index(drop=True)


def prefix_first_rows(events, prefixes, case_id):
    """Position in `events` of the first event of each prefix's case.

    The model encodings store one feature row per event; prefix i then
    covers rows ``first[i] : first[i] + prefixes['prefix_len'][i]``.

    Parameters
    ----------
    events : pd.DataFrame
        events.pkl: the events of each case stored contiguously and in
        chronological order (see `sort_log`).
    prefixes : pd.DataFrame
        Rows of the prefix table.
    case_id : str
        Case id column of `events`.

    Returns
    -------
    np.ndarray of int64, one entry per row of `prefixes`.
    """
    is_first = ~events[case_id].duplicated()
    first_of_case = pd.Series(np.flatnonzero(is_first.to_numpy()),
                              index=events.loc[is_first, case_id].astype(str).to_numpy())
    return first_of_case.loc[prefixes['orig_case_id'].astype(str)].to_numpy(dtype=np.int64)
