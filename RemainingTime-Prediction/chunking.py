"""Chronological, equal-size (in cases) chunks of the training set.

Copied from Suffix-Prediction/chunking.py and adapted to the remaining-time
pipeline: chunks are assigned from the training cases in ``split_cases.csv``
and rows are matched by case id, so the same function serves every model
encoding.

The training set of a log is split into k chunks: chunk 1 holds the oldest
cases (by case start), chunk k the most recent ones. Chunk sizes differ by at
most one case. A training set is named ``"full"`` or ``"chunk{i}of{k}"``.
Validation and test data are the same for every training set.
"""
import os
import re

import numpy as np
import pandas as pd

_CHUNK_RE = re.compile(r'^chunk(\d+)of(\d+)$')


# copied from Suffix-Prediction/chunking.py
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


# copied from Suffix-Prediction/chunking.py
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


def select_train_rows(log_dir, train_set, row_case_ids):
    """Rows of a training encoding that make up `train_set`.

    Chunks are formed over all training cases in ``split_cases.csv``,
    including cases that contribute no prefix, so a chunk's ``n_cases`` can
    exceed the number of distinct case ids among its rows.

    Parameters
    ----------
    log_dir : str
        results_per_log/<log_name> directory containing split_cases.csv.
    train_set : str
        ``"full"`` or ``"chunk{i}of{k}"``.
    row_case_ids : array-like
        Case id of every row of the training encoding (dim 0 order).

    Returns
    -------
    rows : np.ndarray of int
        Indices into `row_case_ids`, in increasing order.
    info : dict
        train_set, chunk, n_chunks, first_case_start, last_case_start
        (ISO strings), n_cases, n_prefixes.
    """
    chunk, n_chunks = parse_train_set(train_set)
    # Case ids as str: numeric ids would otherwise be parsed as int, while
    # the encodings store them as str.
    cases = pd.read_csv(os.path.join(log_dir, 'split_cases.csv'), dtype={'orig_case_id': str})
    cases = cases[cases['split'] == 'train']
    case_starts = pd.Series(pd.to_datetime(cases['case_start'], utc=True).to_numpy(),
                            index=cases['orig_case_id'].to_numpy())

    if chunk is not None:
        chunk_of_case = assign_chunks(case_starts, n_chunks)
        case_starts = case_starts[chunk_of_case.index[chunk_of_case == chunk]]

    row_case_ids = pd.Series(row_case_ids).astype(str)
    rows = np.flatnonzero(row_case_ids.isin(case_starts.index).to_numpy())
    info = {
        'train_set': train_set,
        'chunk': chunk,
        'n_chunks': n_chunks,
        'first_case_start': case_starts.min().isoformat(),
        'last_case_start': case_starts.max().isoformat(),
        'n_cases': int(len(case_starts)),
        'n_prefixes': int(len(rows)),
    }
    return rows, info
