"""results_collector: one CSV row per finished run (Task 8)."""
import json
import pickle

import pandas as pd

from results_collector import collect_results


def _fake_run(root, log, prefix, train_set, run_id, chunk, n_chunks, dl, finished=True):
    d = root / 'results_per_log' / log / f'{prefix}_{train_set}_run{run_id}'
    (d / 'TEST_SET_RESULTS').mkdir(parents=True)
    info = {'train_set': train_set, 'chunk': chunk, 'n_chunks': n_chunks,
            'first_case_start': '2020-01-01T00:00:00+00:00',
            'last_case_start': '2020-06-01T00:00:00+00:00',
            'n_cases': 10, 'n_pairs': 50, 'log': log, 'model': 'SuTraN_NDA', 'run_id': run_id}
    (d / 'train_set_info.json').write_text(json.dumps(info))
    if finished:
        with open(d / 'TEST_SET_RESULTS' / 'averaged_results.pkl', 'wb') as f:
            pickle.dump({'DL sim': dl, 'MAE RRT minutes': 100.0,
                         'MAE TTNE minutes': 10.0, 'best_epoch': 3}, f)


def test_collect_results_one_row_per_finished_run(tmp_path):
    _fake_run(tmp_path, 'logA', 'SUTRAN_NDA', 'full', 1, None, None, 0.5)
    _fake_run(tmp_path, 'logA', 'SUTRAN_NDA', 'chunk1of2', 1, 1, 2, 0.4)
    _fake_run(tmp_path, 'logA', 'SUTRAN_NDA', 'chunk2of2', 2, 2, 2, 0.6)
    _fake_run(tmp_path, 'logA', 'SUTRAN_NDA', 'chunk1of2', 3, 1, 2, 0.0, finished=False)
    (tmp_path / 'results_per_log' / 'logA' / 'unrelated_dir').mkdir()

    out = tmp_path / 'chunk_results.csv'
    df = collect_results(root=str(tmp_path), output_file=str(out))

    assert len(df) == 3
    assert list(df.columns) == ['log', 'model', 'train_set', 'chunk', 'n_chunks', 'run_id',
                                'first_case_start', 'last_case_start', 'n_cases', 'n_pairs',
                                'best_epoch', 'test_DL_sim', 'test_MAE_RRT_min', 'test_MAE_TTNE_min']
    on_disk = pd.read_csv(out)
    assert len(on_disk) == 3
    row = on_disk.set_index(['train_set', 'run_id']).loc[('chunk2of2', 2)]
    assert row['test_DL_sim'] == 0.6 and row['chunk'] == 2 and row['model'] == 'SuTraN_NDA'
