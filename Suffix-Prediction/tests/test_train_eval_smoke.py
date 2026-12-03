"""Smoke test: every model trains 1 epoch on 'full' and on 2 chronological
chunks of a synthetic log, and is evaluated on the shared test set
(Tasks 6, 9-12)."""
import glob
import importlib
import json
import os
import pickle

import pytest
import torch

from create_general_data import _construct_datasets

LOG_NAME = 'synth'
TRAIN_SETS = ['full', 'chunk1of2', 'chunk2of2']

# model name -> (TRAIN_EVAL module, results dir prefix, needs tss_index)
MODELS = {
    'SuTraN_NDA': ('TRAIN_EVAL_SUTRAN_NDA', 'SUTRAN_NDA', True),
    'SuTraN_DA': ('TRAIN_EVAL_SUTRAN_DA', 'SUTRAN_DA', False),
    'CRTP_LSTM_DA': ('TRAIN_EVAL_CRTP_LSTM_DA', 'CRTP_LSTM_DA', False),
    'CRTP_LSTM_NDA': ('TRAIN_EVAL_CRTP_LSTM_ND', 'CRTP_LSTM_NDA', True),
    'ED_LSTM': ('TRAIN_EVAL_ED_LSTM', 'ED_LSTM', True),
    'SEP_LSTM': ('TRAIN_EVAL_SEP_LSTM', 'SEP_LSTM', True),
}


@pytest.fixture(scope='module')
def data_root(tmp_path_factory, synthetic_log_csv_module):
    """Build the synthetic log's tensors once for the whole module."""
    root = tmp_path_factory.mktemp('smoke')
    cwd = os.getcwd()
    os.chdir(root)
    try:
        _construct_datasets(synthetic_log_csv_module, LOG_NAME, plot=False)
    finally:
        os.chdir(cwd)
    return root


@pytest.fixture(scope='module')
def synthetic_log_csv_module(tmp_path_factory):
    from conftest import make_synthetic_log
    path = tmp_path_factory.mktemp('log') / 'synthetic.csv'
    make_synthetic_log().to_csv(path, index=False)
    return str(path)


def _train(model, data_root, train_set, **kw):
    module, _, needs_tss = MODELS[model]
    m = importlib.import_module(module)
    args = {'run_id': 1, 'train_set': train_set, 'num_epochs': 1, **kw}
    if needs_tss:
        tss = int((data_root / 'results_per_log' / LOG_NAME / 'tss_index.txt').read_text())
        args['tss_index'] = tss
    cwd = os.getcwd()
    os.chdir(data_root)
    try:
        m.train_eval(LOG_NAME, **args)
    finally:
        os.chdir(cwd)


@pytest.mark.parametrize('model', list(MODELS))
def test_train_eval_full_and_chunks(model, data_root):
    prefix = MODELS[model][1]
    log_dir = data_root / 'results_per_log' / LOG_NAME
    n_train_rows = torch.load(log_dir / 'train_tensordataset.pt')[0].shape[0]

    pairs = {}
    for train_set in TRAIN_SETS:
        _train(model, data_root, train_set)
        run_dir = log_dir / f'{prefix}_{train_set}_run1'
        results = run_dir / 'TEST_SET_RESULTS' / 'averaged_results.pkl'
        assert results.is_file(), train_set
        with open(results, 'rb') as f:
            avg = pickle.load(f)
        assert {'DL sim', 'MAE RRT minutes', 'MAE TTNE minutes', 'best_epoch'} <= set(avg)
        assert len(glob.glob(str(run_dir / 'model_epoch_*.pt'))) == 1
        info = json.loads((run_dir / 'train_set_info.json').read_text())
        assert info['train_set'] == train_set and info['run_id'] == 1
        pairs[train_set] = info['n_pairs']

    # The two chunks together make up the full training set.
    assert pairs['full'] == n_train_rows == pairs['chunk1of2'] + pairs['chunk2of2']


@pytest.mark.parametrize('model', list(MODELS))
def test_do_train_false_reevaluates_saved_checkpoint(model, data_root):
    prefix = MODELS[model][1]
    run_dir = data_root / 'results_per_log' / LOG_NAME / f'{prefix}_chunk1of2_run1'
    if not run_dir.is_dir():
        _train(model, data_root, 'chunk1of2')
    results = run_dir / 'TEST_SET_RESULTS' / 'averaged_results.pkl'
    with open(results, 'rb') as f:
        before = pickle.load(f)
    results.unlink()

    _train(model, data_root, 'chunk1of2', do_train=False)
    with open(results, 'rb') as f:
        after = pickle.load(f)
    assert after['best_epoch'] == before['best_epoch']
    assert after['DL sim'] == pytest.approx(before['DL sim'])
    assert len(glob.glob(str(run_dir / 'model_epoch_*.pt'))) == 1


def test_collector_one_row_per_model_and_train_set(data_root):
    """Checkpoint C: 6 models x 3 train sets -> 18 collector rows."""
    from results_collector import collect_results
    log_dir = data_root / 'results_per_log' / LOG_NAME
    for model, (_, prefix, _) in MODELS.items():
        for train_set in TRAIN_SETS:
            if not (log_dir / f'{prefix}_{train_set}_run1' / 'TEST_SET_RESULTS' / 'averaged_results.pkl').is_file():
                _train(model, data_root, train_set)

    df = collect_results(root=str(data_root))
    assert len(df) == len(MODELS) * len(TRAIN_SETS) == 18
    assert set(df['model']) == set(MODELS)
    assert df[['best_epoch', 'test_DL_sim', 'test_MAE_RRT_min', 'test_MAE_TTNE_min']].notna().all().all()
