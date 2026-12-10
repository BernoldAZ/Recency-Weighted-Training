"""Chronological equal-case chunks of the training set (Task 5).
Ported from Suffix-Prediction/tests/test_chunking.py."""
import numpy as np
import pandas as pd
import pytest

from chunking import assign_chunks, parse_train_set, select_train_rows


def _write_split_cases(tmp_path, case_lengths, seed=0):
    """Write a split_cases.csv with one training case per entry of
    `case_lengths` (its number of prefix rows; 0 = no prefix), plus two val
    and one test case that chunking must ignore. Case ids are numeric, as in
    the BPIC15 logs. Returns (cases, row_case_ids) for the training rows."""
    rng = np.random.default_rng(seed)
    n = len(case_lengths)
    starts = pd.Timestamp('2020-01-01', tz='UTC') + pd.to_timedelta(rng.uniform(0, 365, n), unit='D')
    cases = pd.DataFrame({'orig_case_id': [str(1000 + i) for i in range(n)],
                          'split': 'train', 'case_start': starts})
    other = pd.DataFrame({'orig_case_id': ['9001', '9002', '9003'],
                          'split': ['val', 'val', 'test'],
                          'case_start': pd.to_datetime(['2021-02-01'] * 3, utc=True)})
    pd.concat([cases, other]).to_csv(tmp_path / 'split_cases.csv', index=False)
    row_case_ids = np.repeat(cases['orig_case_id'].to_numpy(), case_lengths)
    return cases.set_index('orig_case_id'), row_case_ids


@pytest.mark.parametrize('n_cases, n_chunks', [(10, 5), (11, 5), (103, 4), (7, 7)])
def test_assign_chunks_equal_ordered_disjoint(n_cases, n_chunks):
    rng = np.random.default_rng(1)
    starts = pd.Series(pd.Timestamp('2020-01-01', tz='UTC')
                       + pd.to_timedelta(rng.uniform(0, 100, n_cases), unit='D'),
                       index=[f'c{i}' for i in range(n_cases)])
    chunk_of = assign_chunks(starts, n_chunks)

    assert set(chunk_of.index) == set(starts.index)          # every case, once
    sizes = chunk_of.value_counts().reindex(range(1, n_chunks + 1))
    assert sizes.notna().all() and sizes.max() - sizes.min() <= 1
    for c in range(1, n_chunks):                              # chronological
        assert starts[chunk_of == c].max() <= starts[chunk_of == c + 1].min()


def test_assign_chunks_rejects_more_chunks_than_cases():
    starts = pd.Series(pd.to_datetime(['2020-01-01', '2020-01-02'], utc=True), index=['a', 'b'])
    with pytest.raises(ValueError):
        assign_chunks(starts, 3)


@pytest.mark.parametrize('name, expected', [('full', (None, None)),
                                            ('chunk1of5', (1, 5)),
                                            ('chunk12of12', (12, 12))])
def test_parse_train_set(name, expected):
    assert parse_train_set(name) == expected


@pytest.mark.parametrize('name', ['chunk0of5', 'chunk6of5', 'chunk1', 'all', 'chunk1of0'])
def test_parse_train_set_invalid(name):
    with pytest.raises(ValueError):
        parse_train_set(name)


def test_select_invalid_train_set_raises(tmp_path):
    _, row_ids = _write_split_cases(tmp_path, [2, 3, 1, 4, 2])
    with pytest.raises(ValueError):
        select_train_rows(str(tmp_path), 'chunk6of5', row_ids)


def test_select_full_returns_every_row(tmp_path):
    cases, row_ids = _write_split_cases(tmp_path, [3, 5, 0, 4])
    rows, info = select_train_rows(str(tmp_path), 'full', row_ids)
    assert (rows == np.arange(len(row_ids))).all()
    assert info['n_cases'] == 4 and info['n_prefixes'] == len(row_ids)  # zero-prefix case counts
    assert info['chunk'] is None and info['n_chunks'] is None
    assert pd.Timestamp(info['first_case_start']) == cases['case_start'].min()
    assert pd.Timestamp(info['last_case_start']) == cases['case_start'].max()


def test_select_chunks_partition_rows_by_case(tmp_path):
    lengths = list(np.random.default_rng(2).integers(0, 9, 23))   # includes zero-prefix cases
    cases, row_ids = _write_split_cases(tmp_path, lengths)
    starts = cases['case_start']
    chunk_of = assign_chunks(starts, 3)

    all_rows, prev_last = [], None
    for c in range(1, 4):
        rows, info = select_train_rows(str(tmp_path), f'chunk{c}of3', row_ids)
        chunk_cases = list(chunk_of.index[chunk_of == c])
        # Rows of a chunk are exactly all rows of its cases.
        assert set(rows) == set(np.flatnonzero(np.isin(row_ids, chunk_cases)))
        # n_cases counts the chunk's cases, also those without a prefix.
        assert info['n_cases'] == len(chunk_cases) and info['n_prefixes'] == len(rows)
        assert info['chunk'] == c and info['n_chunks'] == 3
        assert pd.Timestamp(info['first_case_start']) == starts[chunk_cases].min()
        assert pd.Timestamp(info['last_case_start']) == starts[chunk_cases].max()
        if prev_last is not None:
            assert prev_last <= starts[chunk_cases].min()
        prev_last = starts[chunk_cases].max()
        all_rows += list(rows)
    assert sorted(all_rows) == list(range(len(row_ids)))


def test_zero_prefix_case_counts_in_its_chunk(tmp_path):
    # 4 cases, 2 chunks; the oldest case has no prefix.
    cases, row_ids = _write_split_cases(tmp_path, [0, 2, 3, 1], seed=5)
    chunk_of = assign_chunks(cases['case_start'], 2)
    empty_case = cases.index[0]
    c = chunk_of[empty_case]
    _, info = select_train_rows(str(tmp_path), f'chunk{c}of2', row_ids)
    assert info['n_cases'] == 2
    assert info['n_prefixes'] == sum(np.isin(row_ids, chunk_of.index[chunk_of == c]))
