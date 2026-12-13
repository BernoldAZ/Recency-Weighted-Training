"""GGNN hyperparameter search, once per log on full (Task 12)."""
import json
import os

from conftest import make_synthetic_log
from run_all_chunks import run_all


def test_search_runs_on_pool_and_params_are_used_by_jobs(tmp_path):
    (tmp_path / 'Logs').mkdir()
    for i, name in enumerate(['synth', 'synth_b']):
        make_synthetic_log(seed=i).to_csv(tmp_path / 'Logs' / f'{name}.csv', index=False)
    progress = tmp_path / 'progress.log'
    kw = dict(models=['DUMMY', 'GGNN'], event_logs=['synth', 'synth_b'], train_sets=['full'],
              workers=3, root=str(tmp_path), progress_file=str(progress), num_epochs=1,
              ggnn_trials=2)

    run_all(run_ids=[1], **kw)
    text = progress.read_text(encoding='utf-8')
    assert text.count('DONE') == 4 and 'ERROR' not in text     # 2 logs x (DUMMY, GGNN)
    for log in ['synth', 'synth_b']:
        log_dir = tmp_path / 'results_per_log' / log
        best = json.loads((log_dir / 'ggnn' / 'best_params.json').read_text())
        assert best['n_trials'] == 2 and best['best_val_MAE_days'] > 0
        assert set(best['params']) == {'neurons', 'layers', 'lr', 'dropout', 'batchsize'}
        assert best['params']['neurons'] in best['width_options']
        # The GGNN job started after its log's search finished and read its result.
        info_path = log_dir / 'GGNN_full_run1' / 'train_set_info.json'
        assert os.path.getmtime(info_path) >= os.path.getmtime(log_dir / 'ggnn' / 'best_params.json')
        assert json.loads(info_path.read_text())['params'] == best['params']
        assert (log_dir / 'DUMMY_full_run1' / 'test_results.json').is_file()
    ggnn_dir = tmp_path / 'results_per_log' / 'synth' / 'ggnn'

    # --force re-evaluates the job but does not rerun the search
    mtime = os.path.getmtime(ggnn_dir / 'best_params.json')
    run_all(run_ids=[1], force=True, **kw)
    assert os.path.getmtime(ggnn_dir / 'best_params.json') == mtime
    assert 'ERROR' not in progress.read_text(encoding='utf-8')
