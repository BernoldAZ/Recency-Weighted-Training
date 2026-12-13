"""Smoke tests of every TRAIN_EVAL_*.train_eval on the synthetic log: full +
2 chunks, each writes the result contract (Tasks 6, 9-11, 15). Select one
model with `-k <MODEL>`."""
import importlib
import json

import numpy as np
import pandas as pd
import pytest

from conftest import make_synthetic_log
from create_general_data import construct_datasets

LOG_NAME = 'synth'
TRAIN_SETS = ['full', 'chunk1of2', 'chunk2of2']
CONTRACT_FILES = ['train_set_info.json', 'test_predictions.csv', 'test_results.json']

# model name -> (module, result-dir prefix)
MODELS = {'DUMMY': ('TRAIN_EVAL_DUMMY', 'DUMMY'),
          'DALSTM': ('TRAIN_EVAL_DALSTM', 'DALSTM'),
          'PT': ('TRAIN_EVAL_PT', 'PT'),
          'GGNN': ('TRAIN_EVAL_GGNN', 'GGNN'),
          'PGTNET': ('TRAIN_EVAL_PGTNET', 'PGTNET')}
NEURAL = ['DALSTM', 'PT', 'GGNN', 'PGTNET']
PGTNET_ATTRS = {'event_attributes': ['org:resource'], 'event_num_att': ['amount'],
                'case_attributes': ['case:Type'], 'case_num_att': ['case:Budget']}


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    """A root dir with the synthetic log's module-1 outputs and encodings
    (no ggnn/best_params.json: GGNN uses its smoke-test parameters)."""
    root = tmp_path_factory.mktemp('smoke')
    log_path = root / 'synth.csv'
    make_synthetic_log().to_csv(log_path, index=False)
    construct_datasets(str(log_path), LOG_NAME, root_dir=str(root), plot=False,
                       dalstm_attributes=['org:resource'], pgtnet_attributes=PGTNET_ATTRS)
    return root


@pytest.mark.parametrize('model', list(MODELS))
def test_train_eval_writes_contract(model, root, monkeypatch):
    module, prefix = MODELS[model]
    monkeypatch.chdir(root)
    m = importlib.import_module(module)
    prefixes = pd.read_parquet(root / 'results_per_log' / LOG_NAME / 'prefixes.parquet')
    test = prefixes[prefixes['split'] == 'test']

    n_cases = {}
    for ts in TRAIN_SETS:
        m.train_eval(LOG_NAME, run_id=1, train_set=ts, num_epochs=1)
        run_dir = root / 'results_per_log' / LOG_NAME / f'{prefix}_{ts}_run1'
        for name in CONTRACT_FILES:
            assert (run_dir / name).is_file(), (ts, name)

        info = json.loads((run_dir / 'train_set_info.json').read_text())
        assert info['log'] == LOG_NAME and info['model'] == model and info['run_id'] == 1
        assert info['train_set'] == ts
        n_cases[ts] = info['n_cases']

        preds = pd.read_csv(run_dir / 'test_predictions.csv')
        results = json.loads((run_dir / 'test_results.json').read_text())
        assert len(preds) == len(test)                          # same test set every time
        assert results['test_MAE_days'] == pytest.approx(
            (preds['y_true_days'] - preds['y_pred_days']).abs().mean())
        assert np.isfinite(results['val_MAE_days'])
        assert np.isfinite(preds['y_pred_days']).all()
        n_ckpt = len(list(run_dir.glob('*.pt'))) + len(list(run_dir.glob('ckpt/*.ckpt')))
        if model in NEURAL:
            assert n_ckpt == 1 and results['best_epoch'] == 1 and results['stopped_epoch'] == 1
            assert (run_dir / 'training_curve.csv').is_file()
        else:
            assert n_ckpt == 0
    assert n_cases['chunk1of2'] + n_cases['chunk2of2'] == n_cases['full']


@pytest.mark.parametrize('model', NEURAL)
def test_no_train_reevaluates_checkpoint(model, root, monkeypatch):
    """do_train=False reloads the best checkpoint and gives the same predictions."""
    module, prefix = MODELS[model]
    monkeypatch.chdir(root)
    m = importlib.import_module(module)
    first = m.train_eval(LOG_NAME, run_id=2, train_set='chunk1of2', num_epochs=1)
    again = m.train_eval(LOG_NAME, run_id=2, train_set='chunk1of2', do_train=False, num_epochs=1)
    assert again['test_MAE_days'] == pytest.approx(first['test_MAE_days'], rel=1e-5)
    assert again['val_MAE_days'] == pytest.approx(first['val_MAE_days'], rel=1e-5)
    # seed = run_id: retraining with the same run id reproduces the result (CPU)
    retrained = m.train_eval(LOG_NAME, run_id=2, train_set='chunk1of2', num_epochs=1,
                             results_dir=str(root / f'{prefix}_repeat'))
    assert retrained['test_MAE_days'] == pytest.approx(first['test_MAE_days'], rel=1e-5)


def test_pgtnet_early_stopping(root, monkeypatch):
    """Patience 2, no warm-up and a flat validation curve: epoch 1 is the
    best, epochs 2 and 3 do not improve, training stops after epoch 3."""
    import TRAIN_EVAL_PGTNET
    from graphgps_adapter import train as pgt_train
    from torch_geometric.graphgym.config import cfg
    monkeypatch.chdir(root)
    build = TRAIN_EVAL_PGTNET.build_config

    def build_short(*args, **kwargs):
        out = build(*args, **kwargs)
        cfg.optim.num_warmup_epochs = 0
        cfg.pgtnet.patience = 2
        return out

    monkeypatch.setattr(TRAIN_EVAL_PGTNET, 'build_config', build_short)
    monkeypatch.setattr(pgt_train, 'validate', lambda *args: 1.0)
    results = TRAIN_EVAL_PGTNET.train_eval(LOG_NAME, run_id=3, train_set='full', num_epochs=10)
    assert results['best_epoch'] == 1 and results['stopped_epoch'] == 3
    run_dir = root / 'results_per_log' / LOG_NAME / 'PGTNET_full_run3'
    assert [p.name for p in run_dir.glob('ckpt/*.ckpt')] == ['0.ckpt']
    assert len(pd.read_csv(run_dir / 'training_curve.csv')) == 3


def test_dummy_per_length_means_with_fallback():
    from TRAIN_EVAL_DUMMY import predict_by_length
    train = pd.DataFrame({'prefix_len': [2, 2, 3, 3, 3, 5],
                          'y_days':     [1., 3., 2., 4., 6., 10.]})
    target = pd.DataFrame({'prefix_len': [2, 3, 4, 5, 9]})
    overall = train['y_days'].mean()                         # 26 / 6
    expected = [2., 4., overall, 10., overall]
    np.testing.assert_allclose(predict_by_length(train, target), expected)


def test_dummy_mae_is_mean_abs_error_of_predictions(root, monkeypatch):
    """test_MAE_days in test_results.json equals the MAE recomputed from the
    chunk's own training prefixes."""
    from TRAIN_EVAL_DUMMY import predict_by_length, train_eval
    from chunking import select_train_rows
    monkeypatch.chdir(root)
    log_dir = root / 'results_per_log' / LOG_NAME
    prefixes = pd.read_parquet(log_dir / 'prefixes.parquet')
    train = prefixes[prefixes['split'] == 'train'].reset_index(drop=True)
    test = prefixes[prefixes['split'] == 'test']
    rows, _ = select_train_rows(str(log_dir), 'chunk2of2', train['orig_case_id'])

    results = train_eval(LOG_NAME, run_id=7, train_set='chunk2of2')
    expected = np.abs(test['y_days'].to_numpy() - predict_by_length(train.iloc[rows], test)).mean()
    assert results['test_MAE_days'] == pytest.approx(expected)
    assert results['best_epoch'] is None and results['stopped_epoch'] is None
