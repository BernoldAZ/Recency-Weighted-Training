"""Chronological equal-case chunks of the training set (Task 5)."""
import numpy as np
import pandas as pd
import pytest

from chunking import assign_chunks, parse_train_set, select_train_rows


def _write_index(tmp_path, case_lengths, seed=0):
    """Write a train_case_index.csv for cases with the given number of rows
    (prefixes). Case starts are random, rows are in case order."""
    rng = np.random.default_rng(seed)
    starts = pd.Timestamp('2020-01-01', tz='UTC') + pd.to_timedelta(
        rng.uniform(0, 365, len(case_lengths)), unit='D')
    rows = []
    for i, (n, s) in enumerate(zip(case_lengths, starts)):
        rows += [(f'c{i}', s)] * n
    index = pd.DataFrame(rows, columns=['orig_case_id', 'case_start'])
    index.insert(0, 'row', np.arange(len(index)))
    index.to_csv(tmp_path / 'train_case_index.csv', index=False)
    return index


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


def test_select_full_returns_every_row(tmp_path):
    index = _write_index(tmp_path, [3, 5, 2, 4])
    rows, info = select_train_rows(str(tmp_path), 'full')
    assert (rows == np.arange(len(index))).all()
    assert info['n_cases'] == 4 and info['n_pairs'] == len(index)
    assert info['chunk'] is None and info['n_chunks'] is None


def test_select_chunks_partition_rows_by_case(tmp_path):
    lengths = list(np.random.default_rng(2).integers(1, 9, 23))
    index = _write_index(tmp_path, lengths)
    starts = index.drop_duplicates('orig_case_id').set_index('orig_case_id')['case_start']
    starts = pd.to_datetime(starts, utc=True)

    all_rows, prev_last = [], None
    for c in range(1, 4):
        rows, info = select_train_rows(str(tmp_path), f'chunk{c}of3')
        cases = set(index.loc[rows, 'orig_case_id'])
        # Rows of a chunk are exactly all rows of its cases.
        assert set(rows) == set(index.index[index['orig_case_id'].isin(cases)])
        assert info['n_cases'] == len(cases) and info['n_pairs'] == len(rows)
        assert info['chunk'] == c and info['n_chunks'] == 3
        assert pd.Timestamp(info['first_case_start']) == starts[list(cases)].min()
        assert pd.Timestamp(info['last_case_start']) == starts[list(cases)].max()
        if prev_last is not None:
            assert prev_last <= starts[list(cases)].min()
        prev_last = starts[list(cases)].max()
        all_rows += list(rows)
    assert sorted(all_rows) == list(range(len(index)))
