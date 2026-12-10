"""ProcessTransformer encoding. Port of the preprocessing in
baselines/processtransformer/ProcessTransformer.py (`xes_to_csv`,
`_remaining_time_helper_func`, `PTDataLoader`).

For a prefix ending at event i (0-based) of a case:

- tokens: the activities of events 0..i, lower-cased with spaces replaced
  by '-', mapped by `x_word_dict` ("[PAD]" = 0, "[UNK]" = 1, then the
  training activities), pre-padded / pre-truncated to `max_len`;
- time features (whole days, `timedelta.days` of second-precision
  timestamps, as in the original): recent_time = t_i - t_{i-2} (0 if
  i <= 1), latest_time = t_i - t_{i-1}, time_passed = sum of latest_time
  over events 1..i;
- target: the remaining time in whole days, t_last - t_i, as in the
  original (SPEC: the PT training target stays floored; predictions are
  scored against the exact remaining time).

Time features and target are standardized with scalers fitted on the
training prefixes. The vocabulary is fitted on the training cases only;
other activities map to "[UNK]" (the original fitted it on the whole log).
TensorFlow's `pad_sequences` is replaced by the NumPy `pad_sequences` below.

Output: <log_dir>/pt/data.pt and pt/meta.json (written last).
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn import preprocessing

from rt_encoding.prefixes import prefix_first_rows

SPLITS = ['train', 'val', 'test']
PAD, UNK = '[PAD]', '[UNK]'


def pad_sequences(sequences, maxlen, value=0):
    """NumPy equivalent of `tf.keras.preprocessing.sequence.pad_sequences`
    with its defaults (dtype='int32', padding='pre', truncating='pre'):
    sequences longer than `maxlen` keep their last `maxlen` items, shorter
    ones are padded with `value` in front."""
    out = np.full((len(sequences), maxlen), value, dtype=np.int32)
    for i, seq in enumerate(sequences):
        trunc = list(seq)[-maxlen:]
        if trunc:
            out[i, -len(trunc):] = trunc
    return out


def _whole_days(delta):
    """`timedelta.days` of a timedelta Series (floor to whole days)."""
    return np.floor(delta.dt.total_seconds() / 86400)


def build(events, prefixes, meta, out_dir):
    """Build the ProcessTransformer encoding of one log.

    Parameters
    ----------
    events : pd.DataFrame
        events.pkl (cases contiguous, chronological, with a 'split' column).
    prefixes : pd.DataFrame
        prefixes.parquet.
    meta : dict
        split_meta.json (column names).
    out_dir : str
        Output folder, e.g. results_per_log/<log>/pt.
    """
    case_id, act, ts = meta['case_id'], meta['act_label'], meta['timestamp']
    ev = events.reset_index(drop=True)
    activity = ev[act].astype(str).str.lower().str.replace(' ', '-')

    # Vocabulary: training activities in order of first appearance.
    x_word_dict = {PAD: 0, UNK: 1}
    for a in pd.unique(activity[ev['split'] == 'train']):
        x_word_dict[a] = len(x_word_dict)
    tokens = activity.map(x_word_dict).fillna(x_word_dict[UNK]).to_numpy(dtype=np.int64)

    # Per-event time features and floored target (timestamps to the second).
    t = ev[ts].dt.floor('s')
    by_case = t.groupby(ev[case_id], sort=False)
    latest = _whole_days(t - by_case.shift(1)).fillna(0)
    recent = _whole_days(t - by_case.shift(2)).fillna(0)
    time_passed = latest.groupby(ev[case_id], sort=False).cumsum()
    y_floor = _whole_days(by_case.transform('max') - t)
    time_feats = np.column_stack([recent, latest, time_passed]).astype(np.float32)

    split_rows = {}
    for split in SPLITS:
        pre = prefixes[prefixes['split'] == split]
        first = prefix_first_rows(ev, pre, case_id)
        length = pre['prefix_len'].to_numpy(dtype=np.int64)
        split_rows[split] = (pre, first, length, first + length - 1)

    _, _, train_len, train_last = split_rows['train']
    max_len = int(train_len.max()) + 1          # get_max_case_length: longest prefix + 1
    time_scaler = preprocessing.StandardScaler().fit(time_feats[train_last])
    y_scaler = preprocessing.StandardScaler().fit(y_floor.to_numpy()[train_last].reshape(-1, 1))

    data = {}
    for split, (pre, first, length, last) in split_rows.items():
        token_x = pad_sequences([tokens[f:f + n] for f, n in zip(first, length)], max_len)
        y = y_scaler.transform(y_floor.to_numpy()[last].reshape(-1, 1)).astype(np.float32)
        data[split] = {
            'token_x': torch.from_numpy(token_x.astype(np.int64)),
            'time_x': torch.from_numpy(time_scaler.transform(time_feats[last]).astype(np.float32)),
            'y': torch.from_numpy(y),
            'prefix_len': torch.from_numpy(length),
            'y_days': torch.from_numpy(pre['y_days'].to_numpy(dtype=np.float32)),
            'orig_case_id': pre['orig_case_id'].astype(str).tolist(),
        }
    data['train_row_case_ids'] = data['train']['orig_case_id']

    os.makedirs(out_dir, exist_ok=True)
    torch.save(data, os.path.join(out_dir, 'data.pt'))
    info = {'vocab_size': len(x_word_dict), 'max_len': max_len,
            'y_mean': float(y_scaler.mean_[0]), 'y_scale': float(y_scaler.scale_[0]),
            'x_word_dict': x_word_dict}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(info, f, indent=2)
    return info
