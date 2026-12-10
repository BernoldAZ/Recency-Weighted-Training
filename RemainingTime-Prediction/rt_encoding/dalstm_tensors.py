"""DALSTM encoding. Port of the preprocessing in baselines/dalstm/DALSTM.py
(`xes_to_csv`, `dalstm_load_dataset`, `dalstm_process`).

Per event, as in `dalstm_load_dataset`: time since case start, time since
the previous event (seconds), time since midnight (seconds), weekday + 1,
the one-hot activity, then each configured event attribute (one-hot if
categorical, raw value if numeric). Every column is divided by its maximum
over the training prefixes (columns with maximum 0 are left as is).

Deviations (SPEC Design Choice E):

- the attributes come from the original baselines/dalstm/preprocessing_config.yaml
  (`event_attributes`; entries for PermitLog, PrepaidTravelCost and
  RequestForPayment were added by this project); a log that is not listed
  there gets no DALSTM encoding until its attributes are chosen;
- the activity / category vocabularies are fitted on the training cases
  only and unseen values map to an all-zero vector. The original used
  Keras' hashing `one_hot` over the whole log;
- features stay float. The original's Keras `pad_sequences` (default dtype
  int32) truncated the normalized features to integers;
- one feature row per event is stored instead of padded prefixes; the
  padded prefix is cut from it at load time (see TRAIN_EVAL_DALSTM).

Output: <log_dir>/dalstm/data.pt and dalstm/meta.json (written last).
"""
import json
import os

import numpy as np
import pandas as pd
import torch
import yaml

from rt_encoding.prefixes import prefix_first_rows

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(_HERE, 'baselines', 'dalstm', 'preprocessing_config.yaml')

# Our log name -> its key in preprocessing_config.yaml, where they differ.
CONFIG_NAMES = {
    'DomesticDeclarations': 'BPIC20_D',
    'InternationalDeclarations': 'BPIC20_I',
}

LIFECYCLE = 'lifecycle:transition'
SPLITS = ['train', 'val', 'test']


def event_attributes(log_name, config_path=CONFIG_PATH):
    """The DALSTM event attributes of a log, or None if it is not configured."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    entry = cfg.get(CONFIG_NAMES.get(log_name, log_name))
    return None if entry is None else list(entry['event_attributes'])


def _one_hot(values, train_values):
    """One-hot matrix over the sorted training categories; unseen -> zeros."""
    cats = np.sort(pd.unique(train_values))
    codes = pd.Categorical(values, categories=cats).codes
    out = np.zeros((len(values), len(cats)), dtype=np.float32)
    known = codes >= 0
    out[np.flatnonzero(known), codes[known]] = 1
    return out


def build(events, prefixes, meta, out_dir, attributes):
    """Build the DALSTM encoding of one log.

    Parameters
    ----------
    events : pd.DataFrame
        events.pkl (cases contiguous, chronological, with a 'split' column).
    prefixes : pd.DataFrame
        prefixes.parquet.
    meta : dict
        split_meta.json (column names).
    out_dir : str
        Output folder, e.g. results_per_log/<log>/dalstm.
    attributes : list of str
        Event attributes to encode after the activity.
    """
    case_id, act, ts = meta['case_id'], meta['act_label'], meta['timestamp']
    ev = events.reset_index(drop=True)
    is_train = (ev['split'] == 'train').to_numpy()

    # lifecycle trick of xes_to_csv: activity + lifecycle, if it varies
    activity = ev[act].astype(str)
    if LIFECYCLE in ev.columns and ev[LIFECYCLE].nunique() > 1:
        activity = activity + '+' + ev[LIFECYCLE].astype(str)

    t = ev[ts]
    by_case = t.groupby(ev[case_id], sort=False)
    blocks = [np.column_stack([
        (t - by_case.transform('min')).dt.total_seconds(),
        (t - by_case.shift()).dt.total_seconds().fillna(0),
        (t - t.dt.normalize()).dt.total_seconds(),
        t.dt.weekday + 1,
    ]).astype(np.float32)]
    blocks.append(_one_hot(activity, activity[is_train]))
    for col in attributes:
        if pd.api.types.is_numeric_dtype(ev[col]):
            blocks.append(ev[col].fillna(0).to_numpy(dtype=np.float32)[:, None])
        else:
            values = ev[col].astype(str)
            blocks.append(_one_hot(values, values[is_train]))
    X = np.hstack(blocks)

    # Max-normalization over the events of the training prefixes.
    train_pre = prefixes[prefixes['split'] == 'train']
    first = prefix_first_rows(ev, train_pre, case_id)
    in_train_prefix = np.zeros(len(ev), dtype=bool)
    for f, n in zip(first, train_pre['prefix_len'].to_numpy()):
        in_train_prefix[f:f + n] = True
    col_max = np.maximum(X[in_train_prefix].max(axis=0), 0)
    X = np.where(col_max > 0, X / np.where(col_max > 0, col_max, 1), X).astype(np.float32)

    data = {'X': torch.from_numpy(X)}
    for split in SPLITS:
        pre = prefixes[prefixes['split'] == split]
        data[split] = {
            'first': torch.from_numpy(prefix_first_rows(ev, pre, case_id)),
            'prefix_len': torch.from_numpy(pre['prefix_len'].to_numpy(dtype=np.int64)),
            'y_days': torch.from_numpy(pre['y_days'].to_numpy(dtype=np.float32)),
            'orig_case_id': pre['orig_case_id'].astype(str).tolist(),
        }
    data['train_row_case_ids'] = data['train']['orig_case_id']

    os.makedirs(out_dir, exist_ok=True)
    torch.save(data, os.path.join(out_dir, 'data.pt'))
    info = {'input_size': int(X.shape[1]),
            'max_len': int(train_pre['prefix_len'].max()),
            'attributes': list(attributes)}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(info, f, indent=2)
    return info
