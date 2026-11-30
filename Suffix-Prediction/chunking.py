"""Chronological, equal-size (in cases) chunks of the training set.

The training set of a log is split into k chunks: chunk 1 holds the oldest
cases (by case start), chunk k the most recent ones. Chunk sizes differ by at
most one case. A training set is named ``"full"`` or ``"chunk{i}of{k}"``.

Chunks are selected as row subsets of the training tensors, using
``train_case_index.csv`` written by ``create_general_data.py``, so the
validation and test tensors are the same for every training set.
"""
import os
import re

import numpy as np
import pandas as pd

_CHUNK_RE = re.compile(r'^chunk(\d+)of(\d+)$')


def parse_train_set(train_set):
    """Parse a training set name.

    Parameters
    ----------
    train_set : str
        ``"full"`` or ``"chunk{i}of{k}"`` with 1 <= i <= k.

    Returns
    -------
    chunk, n_chunks : (int, int) or (None, None)
        1-based chunk index and number of chunks; (None, None) for "full".
    """
    if train_set == 'full':
        return None, None
    m = _CHUNK_RE.match(train_set)
    if not m:
        raise ValueError(f"train_set must be 'full' or 'chunk<i>of<k>', got {train_set!r}")
    chunk, n_chunks = int(m.group(1)), int(m.group(2))
    if not 1 <= chunk <= n_chunks:
        raise ValueError(f"chunk index out of range in {train_set!r}")
    return chunk, n_chunks


def assign_chunks(case_starts, n_chunks):
    """Assign each case to one of `n_chunks` chronological chunks.

    Parameters
    ----------
    case_starts : pd.Series
        Case start timestamps, indexed by case id.
    n_chunks : int

    Returns
    -------
    chunk_of_case : pd.Series
        Case id -> chunk number (1 = oldest cases). Chunk sizes differ by at
        most one case. Ties in start time are broken by case id, so the
        assignment is deterministic.
    """
    if n_chunks > len(case_starts):
        raise ValueError(f"{n_chunks} chunks requested for only {len(case_starts)} cases")
    order = (case_starts.rename('start').rename_axis('case').reset_index()
             .sort_values(['start', 'case'], kind='mergesort')['case'].to_numpy())
    chunk_of_case = pd.Series(0, index=order, dtype=int)
    for c, part in enumerate(np.array_split(order, n_chunks), start=1):
        chunk_of_case[part] = c
    return chunk_of_case


def select_train_rows(log_dir, train_set):
    """Rows of the training tensors that make up `train_set`.

    Parameters
    ----------
    log_dir : str
        results_per_log/<log_name> directory containing train_case_index.csv.
    train_set : str
        ``"full"`` or ``"chunk{i}of{k}"``.

    Returns
    -------
    rows : np.ndarray of int
        Indices into dim 0 of every training tensor, in increasing order.
    info : dict
        train_set, chunk, n_chunks, first_case_start, last_case_start
        (ISO strings), n_cases, n_pairs.
    """
    chunk, n_chunks = parse_train_set(train_set)
    index = pd.read_csv(os.path.join(log_dir, 'train_case_index.csv'))
    index['case_start'] = pd.to_datetime(index['case_start'], utc=True)

    if chunk is None:
        selected = index
    else:
        case_starts = index.drop_duplicates('orig_case_id').set_index('orig_case_id')['case_start']
        chunk_of_case = assign_chunks(case_starts, n_chunks)
        cases = chunk_of_case.index[chunk_of_case == chunk]
        selected = index[index['orig_case_id'].isin(cases)]

    info = {
        'train_set': train_set,
        'chunk': chunk,
        'n_chunks': n_chunks,
        'first_case_start': selected['case_start'].min().isoformat(),
        'last_case_start': selected['case_start'].max().isoformat(),
        'n_cases': int(selected['orig_case_id'].nunique()),
        'n_pairs': int(len(selected)),
    }
    return selected['row'].to_numpy(), info
