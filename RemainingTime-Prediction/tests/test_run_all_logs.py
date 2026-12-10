"""run_all_logs: every log in a folder -> split + prefix table + one summary
row per log (Task 4). Ported from Suffix-Prediction/tests/test_run_all_logs.py."""
import pandas as pd

from conftest import make_synthetic_log
from create_general_data import run_all_logs


def test_run_all_logs_summary_with_error_row(tmp_path):
    logs = tmp_path / 'Logs'
    logs.mkdir()
    make_synthetic_log(seed=1).to_csv(logs / 'log_a.csv', index=False)
    make_synthetic_log(seed=2).to_csv(logs / 'log_b.csv', index=False)
    (logs / 'broken.csv').write_text('this,is,not\nan,event,log\n')
    (logs / 'notes.txt').write_text('not a log, must be ignored')

    out_root = tmp_path / 'out'
    summary_path = tmp_path / 'split_summary.csv'
    run_all_logs(str(logs), str(summary_path), n_workers=2, root_dir=str(out_root), plot=False)

    summary = pd.read_csv(summary_path, keep_default_na=False).set_index('log')
    assert sorted(summary.index) == ['broken', 'log_a', 'log_b']
    assert list(summary.columns) == ['n_train', 'train_prefixes', 'n_val', 'val_prefixes',
                                     'n_test', 'test_prefixes', 'max_days',
                                     'norm_factor_days', 'error']

    for name in ['log_a', 'log_b']:
        row = summary.loc[name]
        assert row['error'] == ''
        assert int(row['n_train']) > 0 and int(row['test_prefixes']) > 0
        assert float(row['max_days']) > 0 and float(row['norm_factor_days']) > 0
        assert (out_root / 'results_per_log' / name / 'prefixes.parquet').is_file()

    assert summary.loc['broken', 'error'] != ''
