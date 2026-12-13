"""PGTNet encoding. Port of `get_global_stat_func` (global statistics) and
`graph_conversion_func` from GTconvertor.py.

A prefix of length k becomes a directed graph: one node per distinct
activity class (activity, lifecycle) in the prefix, holding its type
index; one edge per directly-follows pair of classes. Edge features, as in
the original, in this order:

- 7 special features: occurrences / max_case_df, duration of the last
  occurrence and sum of all occurrence durations (/ norm_factor_days),
  time since case start, time of day and time of week of the target event
  (only if the last occurrence ends at the prefix's last event, else 0),
  number of active cases at the target event / max_active_cases;
- the case attributes: one-hot categorical, then min-max scaled numeric
  (NaN -> the training average);
- the target event of the last occurrence: one-hot categorical event
  attributes, then min-max scaled numeric ones (NaN -> training average).

The target is the remaining time in days / norm_factor_days. Each graph
keeps `cid` (case id) and `pl` (prefix length).

Deviations from GTconvertor.py (SPEC Decision 4):

- the prefixes are those of prefixes.parquet (our split, not 64/16/20);
- everything is fitted on the training cases only: the class vocabulary
  (+ an `UNK` type for unseen classes), the one-hot categories (unseen or
  NaN -> zeros), numeric min / max / average, `max_case_df`,
  `max_active_cases` and the normalization factor. The original fitted the
  vocabulary, one-hot encoders and `max_case_df` on the whole log;
- `max_active_cases` is the maximum over the training event timestamps;
  the active-case count of an event uses every retained case, as the
  original used every case of the log (its own max loop read the first N
  cases of the unsorted log, a bug);
- nodes are ordered by first appearance in the prefix (the original used
  the order of a Python set, which depends on the hash seed), and the
  type indices follow the sorted vocabulary; graphs keep prefix-table order
  instead of being shuffled (GraphGPS shuffles the training loader);
- a numeric attribute with max == min scales to 0 (the original divided
  by zero).

Attributes: the four lists of conversion_configs/<file>.yaml (SPEC Decision
5); `dataset_name`, `train_val_test_ratio` and `target_normalization` are
ignored (the target is always normalized, as in every original config).

Output: <log_dir>/pgtnet/{train,val,test}.pt (InMemoryDataset.collate of
the graphs of each split), pgtnet/train_row_case_ids.json (case id of every
training graph) and pgtnet/meta.json (written last).
"""
import bisect
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.data import Data, InMemoryDataset

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(_HERE, 'conversion_configs')

# Our log name -> its file in conversion_configs/ (SPEC Decision 5).
CONFIG_FILES = {
    **{f'BPIC15_{k}': f'bpic15m{k}' for k in range(1, 6)},
    'Sepsis': 'sepsis',
    'DomesticDeclarations': 'bpic20d',
    'InternationalDeclarations': 'bpic20i',
    'PermitLog': 'permitlog',
    'PrepaidTravelCost': 'prepaidtravelcost',
    'RequestForPayment': 'requestforpayment',
}
ATTRIBUTE_KEYS = ['event_attributes', 'event_num_att', 'case_attributes', 'case_num_att']
LIFECYCLE = 'lifecycle:transition'
UNK = 'UNK'
N_SPECIAL = 7
SPLITS = ['train', 'val', 'test']


def attributes(log_name, config_dir=CONFIG_DIR):
    """The four attribute lists of a log (case attributes with the 'case:'
    prefix of our columns, as `case_full_func` adds it), or None if the log
    has no conversion config."""
    if log_name not in CONFIG_FILES:
        return None
    with open(os.path.join(config_dir, CONFIG_FILES[log_name] + '.yaml')) as f:
        cfg = yaml.safe_load(f)
    attrs = {k: list(cfg.get(k) or []) for k in ATTRIBUTE_KEYS}
    attrs['case_attributes'] = ['case:' + a for a in attrs['case_attributes']]
    attrs['case_num_att'] = ['case:' + a for a in attrs['case_num_att']]
    return attrs


def _classes(ev, act):
    """Activity class of every event: (activity, lifecycle), as in the
    original (lifecycle None when the log has no lifecycle column)."""
    lifecycle = ev[LIFECYCLE] if LIFECYCLE in ev.columns else pd.Series([None] * len(ev))
    return list(zip(ev[act].astype(str), lifecycle.where(lifecycle.notna(), None)))


def _num_stats(values):
    """min, max, average of the non-NaN values (get_global_stat_func)."""
    v = pd.to_numeric(values, errors='coerce').dropna().astype(float)
    return float(v.min()), float(v.max()), float(v.mean())


def _categories(values):
    """Sorted str categories of the non-NaN values."""
    return sorted(values.dropna().astype(str).unique())


def _scaled(value, stats):
    lo, hi, avg = stats
    value = pd.to_numeric(value, errors='coerce')
    if pd.isna(value):
        value = avg
    return (float(value) - lo) / (hi - lo) if hi > lo else 0.0


def _one_hot(value, categories):
    out = np.zeros(len(categories))
    if not pd.isna(value):
        i = bisect.bisect_left(categories, str(value))
        if i < len(categories) and categories[i] == str(value):
            out[i] = 1
    return out


def active_cases(sorted_starts, sorted_ends, t):
    """Copied from GTconvertor.py (`ActiveCase`): cases started at or
    before t minus cases ended at or before t."""
    return bisect.bisect_right(sorted_starts, t) - bisect.bisect_right(sorted_ends, t)


def fit_stats(events, meta, attrs):
    """Global statistics of `get_global_stat_func`, fitted on the training
    cases (SPEC Decision 4).

    Parameters
    ----------
    events : pd.DataFrame
        events.pkl (cases contiguous, chronological, with a 'split' column).
    meta : dict
        split_meta.json (column names, norm_factor_days).
    attrs : dict
        The four attribute lists (see `attributes`).

    Returns
    -------
    stats : dict
        node_class_dict (class -> type index, UNK last), max_case_df,
        sorted_starts / sorted_ends (all retained cases), max_active_cases,
        case_categories / event_categories (lists of sorted categories),
        case_num_stats / event_num_stats (lists of (min, max, avg)),
        norm_factor_days, edge_dim.
    """
    case_id, act, ts = meta['case_id'], meta['act_label'], meta['timestamp']
    ev = events.reset_index(drop=True)
    train = ev[ev['split'] == 'train']
    classes = _classes(train, act)

    # Vocabulary (source classes, as the original: every event but the last
    # of each case) and max_case_df, over the training cases.
    vocab, max_case_df = set(), 0
    for _, idx in train.groupby(case_id, sort=False).indices.items():
        cls = [classes[i] for i in idx]
        vocab.update(cls[:-1])
        if len(cls) > 1:
            max_case_df = max(max_case_df, max(Counter(zip(cls, cls[1:])).values()))
    node_class_dict = {c: i for i, c in enumerate(sorted(vocab, key=str))}
    node_class_dict[UNK] = len(node_class_dict)

    bounds = ev.groupby(case_id, sort=False)[ts].agg(['min', 'max'])
    sorted_starts, sorted_ends = sorted(bounds['min']), sorted(bounds['max'])
    max_active_cases = max(active_cases(sorted_starts, sorted_ends, t)
                           for t in train[ts].unique())

    stats = {
        'node_class_dict': node_class_dict,
        'max_case_df': int(max_case_df),
        'sorted_starts': sorted_starts,
        'sorted_ends': sorted_ends,
        'max_active_cases': int(max_active_cases),
        'case_categories': [_categories(train[c]) for c in attrs['case_attributes']],
        'case_num_stats': [_num_stats(train[c]) for c in attrs['case_num_att']],
        'event_categories': [_categories(train[c]) for c in attrs['event_attributes']],
        'event_num_stats': [_num_stats(train[c]) for c in attrs['event_num_att']],
        'norm_factor_days': float(meta['norm_factor_days']),
    }
    stats['edge_dim'] = (N_SPECIAL + sum(map(len, stats['case_categories']))
                         + len(attrs['case_num_att'])
                         + sum(map(len, stats['event_categories']))
                         + len(attrs['event_num_att']))
    return stats


def case_graphs(case_events, prefix_lens, act, ts, attrs, stats):
    """The graphs of one case's prefixes (graph_conversion_func).

    Parameters
    ----------
    case_events : pd.DataFrame
        All events of the case, chronological.
    prefix_lens : iterable of int
        Prefix lengths to convert (from prefixes.parquet).
    act, ts : str
        Column names.
    attrs, stats : dict
        See `attributes` and `fit_stats`.

    Returns
    -------
    list of torch_geometric.data.Data with x, edge_index, edge_attr, y, cid, pl.
    """
    case_id = str(case_events['_cid'].iloc[0])
    classes = _classes(case_events, act)
    times = list(case_events[ts])
    case_start, case_end = times[0], times[-1]
    norm = stats['norm_factor_days']
    first = case_events.iloc[0]
    case_feat = np.concatenate(
        [_one_hot(first[c], cats) for c, cats in zip(attrs['case_attributes'], stats['case_categories'])]
        + [np.array([_scaled(first[c], s)]) for c, s in zip(attrs['case_num_att'], stats['case_num_stats'])]
        + [np.zeros(0)])
    # Event part of the edge features of every event (as the target event).
    event_feat = [np.concatenate(
        [_one_hot(row[c], cats) for c, cats in zip(attrs['event_attributes'], stats['event_categories'])]
        + [np.array([_scaled(row[c], s)]) for c, s in zip(attrs['event_num_att'], stats['event_num_stats'])]
        + [np.zeros(0)]) for _, row in case_events.iterrows()]
    n_active = [active_cases(stats['sorted_starts'], stats['sorted_ends'], t) / stats['max_active_cases']
                for t in times]
    node_type = [stats['node_class_dict'].get(c, stats['node_class_dict'][UNK]) for c in classes]

    graphs = []
    for k in prefix_lens:
        k = int(k)
        nodes = list(dict.fromkeys(classes[:k]))            # first-appearance order
        pos = {c: i for i, c in enumerate(nodes)}
        # Per directly-follows pair: occurrences, last target index, last and summed duration.
        edges = {}
        for j in range(k - 1):
            key = (pos[classes[j]], pos[classes[j + 1]])
            dur = (times[j + 1] - times[j]).total_seconds() / 86400 / norm
            n, _, _, total = edges.get(key, (0, None, 0.0, 0.0))
            edges[key] = (n + 1, j + 1, dur, total + dur)

        edge_attr = np.zeros((len(edges), stats['edge_dim']))
        for e, (n, tgt, last_dur, sum_dur) in enumerate(edges.values()):
            if tgt == k - 1:                                # only for the prefix's last event
                t = times[tgt]
                f1 = (t - case_start).total_seconds() / 86400 / norm
                f2 = t.hour / 24 + t.minute / 60 / 24 + t.second / 3600 / 24
                f3 = (t.weekday() + f2) / 7
            else:
                f1 = f2 = f3 = 0
            special = [n / stats['max_case_df'], last_dur, sum_dur, f1, f2, f3, n_active[tgt]]
            edge_attr[e] = np.concatenate([special, case_feat, event_feat[tgt]])

        y = (case_end - times[k - 1]).total_seconds() / 86400 / norm
        graphs.append(Data(
            x=torch.tensor([[node_type[classes.index(c)]] for c in nodes], dtype=torch.long),
            edge_index=torch.tensor(list(edges), dtype=torch.long).t().contiguous(),
            edge_attr=torch.from_numpy(edge_attr).float(),
            y=torch.tensor(y, dtype=torch.float),
            cid=case_id, pl=k))
    return graphs


def load_split(enc_dir, split):
    """The graphs of one split, as a list of Data (in prefix-table order)."""
    ds = InMemoryDataset()
    ds.data, ds.slices = torch.load(os.path.join(enc_dir, f'{split}.pt'))
    return [ds.get(i) for i in range(len(ds))]


def build(events, prefixes, meta, out_dir, attrs):
    """Build the PGTNet encoding of one log.

    Parameters
    ----------
    events : pd.DataFrame
        events.pkl (cases contiguous, chronological, with a 'split' column).
    prefixes : pd.DataFrame
        prefixes.parquet.
    meta : dict
        split_meta.json.
    out_dir : str
        Output folder, e.g. results_per_log/<log>/pgtnet.
    attrs : dict
        The four attribute lists (see `attributes`).
    """
    case_id, act, ts = meta['case_id'], meta['act_label'], meta['timestamp']
    stats = fit_stats(events, meta, attrs)
    ev = events.reset_index(drop=True).assign(_cid=lambda d: d[case_id].astype(str))
    case_events = dict(tuple(ev.groupby('_cid', sort=False)))

    os.makedirs(out_dir, exist_ok=True)
    counts = {}
    for split in SPLITS:
        pre = prefixes[prefixes['split'] == split]
        graphs = []
        # prefixes.parquet is ordered by case, then prefix length
        for cid, lens in pre.groupby(pre['orig_case_id'].astype(str), sort=False)['prefix_len']:
            graphs += case_graphs(case_events[cid], lens, act, ts, attrs, stats)
        torch.save(InMemoryDataset.collate(graphs), os.path.join(out_dir, f'{split}.pt'))
        counts[split] = len(graphs)
        if split == 'train':        # for chunking.select_train_rows
            with open(os.path.join(out_dir, 'train_row_case_ids.json'), 'w') as f:
                json.dump([g.cid for g in graphs], f)

    info = {'num_node_types': len(stats['node_class_dict']),
            'edge_dim': stats['edge_dim'],
            'norm_factor_days': stats['norm_factor_days'],
            'max_case_df': stats['max_case_df'],
            'max_active_cases': stats['max_active_cases'],
            'n_graphs': counts,
            'attributes': attrs}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(info, f, indent=2)
    return info
