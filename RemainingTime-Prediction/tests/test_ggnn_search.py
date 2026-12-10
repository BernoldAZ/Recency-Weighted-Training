"""GGNN hyperparameter search, once per log on full (Task 12)."""
import json
import os

from conftest import make_synthetic_log
from run_all_chunks import run_all


def test_search_prephase_writes_params_used_by_jobs(tmp_path):
    (tmp_path / 'Logs').mkdir()
    make_synthetic_log().to_csv(tmp_path / 'Logs' / 'synth.csv', index=False)
    progress = tmp_path / 'progress.log'
    kw = dict(models=['GGNN'], event_logs=['synth'], train_sets=['full'], workers=1,
              root=str(tmp_path), progress_file=str(progress), num_epochs=1, ggnn_trials=2)

    run_all(run_ids=[1], **kw)
    ggnn_dir = tmp_path / 'results_per_log' / 'synth' / 'ggnn'
    best = json.loads((ggnn_dir / 'best_params.json').read_text())
    assert best['n_trials'] == 2 and best['best_val_MAE_days'] > 0
    assert set(best['params']) == {'neurons', 'layers', 'lr', 'dropout', 'batchsize'}
    assert best['params']['neurons'] in best['width_options']

    info = json.loads((tmp_path / 'results_per_log' / 'synth' / 'GGNN_full_run1'
                       / 'train_set_info.json').read_text())
    assert info['params'] == best['params']                   # the job read it

    # --force re-evaluates the job but does not rerun the search
    mtime = os.path.getmtime(ggnn_dir / 'best_params.json')
    run_all(run_ids=[1], force=True, **kw)
    assert os.path.getmtime(ggnn_dir / 'best_params.json') == mtime
    assert 'ERROR' not in progress.read_text(encoding='utf-8')
