"""GGNN encoding. Port of the preprocessing in baselines/GGNN/GGNN.py
(`get_features`, `Extract_prefix`, `Get_dataset`, `GGNN_process`).

A prefix of length k is a chain graph over its k events. Node j holds, as
in `Get_dataset`: the one-hot activity, j + 1, time since the previous event
/ divisor, time since case start / divisor2, time since midnight / 86400 and
weekday / 7. Edge j -> j+1 has weight 0 if both activities are equal, -1 if
activity j+1 already occurred in the prefix, 1 otherwise. The target is the
remaining time / divisor_rt.

All of these only depend on the events up to j+1, so one node row and one
outgoing edge weight are stored per event; the graph of a prefix is cut from
them at load time (TRAIN_EVAL_GGNN). The one-hot encoder (categories =
training activities; unseen -> all zeros, `handle_unknown='ignore'`) and the
three divisors (means over the training cases / prefixes) are fitted on the
full training set only. The original fitted the encoder on the whole log.

Output: <log_dir>/ggnn/data.pt and ggnn/meta.json (written last).
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from rt_encoding.prefixes import prefix_first_rows

SPLITS = ['train', 'val', 'test']
N_TIME_FEATURES = 5          # position, 2 durations, midnight, weekday


def build(events, prefixes, meta, out_dir):
    """Build the GGNN encoding of one log.

    Parameters
    ----------
    events : pd.DataFrame
        events.pkl (cases contiguous, chronological, with a 'split' column).
    prefixes : pd.DataFrame
        prefixes.parquet.
    meta : dict
        split_meta.json (column names).
    out_dir : str
        Output folder, e.g. results_per_log/<log>/ggnn.
    """
    case_id, act, ts = meta['case_id'], meta['act_label'], meta['timestamp']
    ev = events.reset_index(drop=True)
    is_train = (ev['split'] == 'train').to_numpy()
    activity = ev[act].astype(str)
    case = ev[case_id]

    t = ev[ts]
    by_case = t.groupby(case, sort=False)
    since_last = (t - by_case.shift()).dt.total_seconds().fillna(0).to_numpy()
    since_start = (t - by_case.transform('min')).dt.total_seconds().to_numpy()

    # Normalization coefficients from the training cases (GGNN_process)
    train_pre = prefixes[prefixes['split'] == 'train']
    divisor = float(since_last[is_train].mean())
    divisor2 = float(since_start[is_train].mean())
    divisor_rt = float(train_pre['y_days'].mean() * 86400)

    activities = np.sort(pd.unique(activity[is_train]))
    codes = pd.Categorical(activity, categories=activities).codes
    n_act = len(activities)
    X = np.zeros((len(ev), n_act + N_TIME_FEATURES), dtype=np.float32)
    known = codes >= 0
    X[np.flatnonzero(known), codes[known]] = 1
    X[:, n_act] = case.groupby(case, sort=False).cumcount().to_numpy() + 1
    X[:, n_act + 1] = since_last / divisor
    X[:, n_act + 2] = since_start / divisor2
    X[:, n_act + 3] = (t - t.dt.normalize()).dt.total_seconds().to_numpy() / 86400
    X[:, n_act + 4] = t.dt.weekday.to_numpy() / 7

    # Weight of the edge from each event to the next one of its case.
    edge_w = np.zeros(len(ev), dtype=np.float32)
    acts, cases = activity.to_numpy(), case.to_numpy()
    seen = set()
    for j in range(len(ev) - 1):
        if cases[j] != cases[j - 1] or j == 0:
            seen = set()
        seen.add(acts[j])
        if cases[j + 1] != cases[j]:
            continue
        if acts[j] == acts[j + 1]:
            edge_w[j] = 0
        elif acts[j + 1] in seen:
            edge_w[j] = -1
        else:
            edge_w[j] = 1

    data = {'X': torch.from_numpy(X), 'edge_w': torch.from_numpy(edge_w)}
    for split in SPLITS:
        pre = prefixes[prefixes['split'] == split]
        y_days = pre['y_days'].to_numpy(dtype=np.float64)
        data[split] = {
            'first': torch.from_numpy(prefix_first_rows(ev, pre, case_id)),
            'prefix_len': torch.from_numpy(pre['prefix_len'].to_numpy(dtype=np.int64)),
            'y': torch.from_numpy((y_days * 86400 / divisor_rt).astype(np.float32)),
            'y_days': torch.from_numpy(y_days.astype(np.float32)),
            'orig_case_id': pre['orig_case_id'].astype(str).tolist(),
        }
    data['train_row_case_ids'] = data['train']['orig_case_id']

    os.makedirs(out_dir, exist_ok=True)
    torch.save(data, os.path.join(out_dir, 'data.pt'))
    info = {'n_activities': n_act, 'n_features': n_act + N_TIME_FEATURES,
            'divisor': divisor, 'divisor2': divisor2, 'divisor_rt': divisor_rt}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(info, f, indent=2)
    return info


def width_options(n_features, n_activities):
    """GatedGraphConv width options of the GGNN search (SPEC Design Choice D).

    The original options {40, 60, 80, 100}, keeping only widths >= the node
    feature size (GatedGraphConv rejects wider inputs). If fewer than two
    remain, the pair {ceil(vocab/20)*20 + 20, + 40} with vocab = activities
    + UNK, which replaces the original's hard-coded BPIC15 options {420, 440}.
    """
    options = [w for w in (40, 60, 80, 100) if w >= n_features]
    if len(options) >= 2:
        return options
    base = -(-(n_activities + 1) // 20) * 20
    return [base + 20, base + 40]
