"""results_collector: one CSV row per finished run (Task 8).
Ported from Suffix-Prediction/tests/test_results_collector.py."""
import json

import pandas as pd
import pytest

from results_collector import collect_results


def _fake_run(root, log, prefix, train_set, run_id, chunk, n_chunks, mae, finished=True):
    d = root / 'results_per_log' / log / f'{prefix}_{train_set}_run{run_id}'
    d.mkdir(parents=True)
    info = {'train_set': train_set, 'chunk': chunk, 'n_chunks': n_chunks,
            'first_case_start': '2020-01-01T00:00:00+00:00',
            'last_case_start': '2020-06-01T00:00:00+00:00',
            'n_cases': 10, 'n_prefixes': 50, 'log': log, 'model': 'DUMMY', 'run_id': run_id}
    (d / 'train_set_info.json').write_text(json.dumps(info))
    if finished:
        (d / 'test_results.json').write_text(json.dumps(
            {'test_MAE_days': mae, 'val_MAE_days': 1.5, 'best_epoch': None, 'stopped_epoch': None}))


def test_collect_results_one_row_per_finished_run(tmp_path):
    _fake_run(tmp_path, 'logA', 'DUMMY', 'full', 1, None, None, 5.0)
    _fake_run(tmp_path, 'logA', 'DUMMY', 'chunk1of2', 1, 1, 2, 6.0)
    _fake_run(tmp_path, 'logA', 'DUMMY', 'chunk2of2', 2, 2, 2, 4.0)
    _fake_run(tmp_path, 'logA', 'DUMMY', 'chunk1of2', 3, 1, 2, 0.0, finished=False)
    (tmp_path / 'results_per_log' / 'logA' / 'unrelated_dir').mkdir()

    out = tmp_path / 'chunk_results.csv'
    with pytest.warns(UserWarning, match='no test_results.json'):
        df = collect_results(root=str(tmp_path), output_file=str(out))

    assert len(df) == 3
    assert list(df.columns) == ['log', 'model', 'train_set', 'chunk', 'n_chunks', 'run_id',
                                'first_case_start', 'last_case_start', 'n_cases', 'n_prefixes',
                                'best_epoch', 'stopped_epoch', 'val_MAE_days', 'test_MAE_days']
    on_disk = pd.read_csv(out)
    assert len(on_disk) == 3
    row = on_disk.set_index(['train_set', 'run_id']).loc[('chunk2of2', 2)]
    assert row['test_MAE_days'] == 4.0 and row['chunk'] == 2 and row['model'] == 'DUMMY'
    assert on_disk['train_set'].iloc[0] == 'full'      # full sorts first
