"""graphgps_adapter (Task 14): the PyG-EVENTLOG loader through GraphGym,
the registered edge encoders, and build_config."""
import json

import pandas as pd
import pytest
import yaml

import graphgps_adapter  # noqa: F401  (registration)
from conftest import make_synthetic_log
from create_general_data import construct_datasets
from graphgps_adapter.config import DEFAULT_CONFIG, build_config
from test_pgtnet_graphs import SYNTH_ATTRS
from torch_geometric.graphgym.loader import create_loader
from torch_geometric.graphgym.register import edge_encoder_dict, loader_dict

LOG_NAME = 'synth'


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp('adapter')
    log_path = root / 'synth.csv'
    make_synthetic_log().to_csv(log_path, index=False)
    construct_datasets(str(log_path), LOG_NAME, root_dir=str(root), plot=False,
                       dalstm_attributes=['org:resource'], pgtnet_attributes=SYNTH_ATTRS)
    return root


def _flatten(node, prefix=''):
    out = {}
    for k, v in node.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f'{prefix}{k}.'))
        else:
            out[f'{prefix}{k}'] = v
    return out


@pytest.mark.parametrize('train_set', ['full', 'chunk1of2'])
def test_loader_returns_split_sizes(root, tmp_path, train_set):
    log_dir = root / 'results_per_log' / LOG_NAME
    meta = json.loads((log_dir / 'pgtnet' / 'meta.json').read_text())
    prefixes = pd.read_parquet(log_dir / 'prefixes.parquet')
    build_config(LOG_NAME, meta['num_node_types'], meta['edge_dim'], run_id=1,
                 out_dir=str(tmp_path), train_set=train_set,
                 results_root=str(root / 'results_per_log'))
    train, val, test = (loader.dataset for loader in create_loader())

    cases = pd.read_csv(log_dir / 'split_cases.csv')
    train_cases = cases[cases['split'] == 'train'].sort_values('case_start')
    if train_set == 'chunk1of2':        # oldest half of the training cases (75 of 150)
        train_cases = train_cases.iloc[:(len(train_cases) + 1) // 2]
    expected = prefixes[(prefixes['split'] == 'train')
                        & prefixes['orig_case_id'].isin(train_cases['orig_case_id'])]
    assert len(train) == len(expected)
    assert sorted(g.cid for g in train) == sorted(expected['orig_case_id'].astype(str))
    assert len(val) == (prefixes['split'] == 'val').sum()
    assert len(test) == (prefixes['split'] == 'test').sum()
    # GraphGPS added the positional encodings
    g = test[0]
    assert hasattr(g, 'EigVecs') and hasattr(g, 'pestat_RWSE')


def test_edge_encoders_and_loader_registered():
    from graphgps_adapter.edge_encoders import LinearEdgeEncoder, TwoLayerLinearEdgeEncoder
    assert edge_encoder_dict['TwoLayerLinearEdge'] is TwoLayerLinearEdgeEncoder
    assert edge_encoder_dict['LinearEdge'] is LinearEdgeEncoder
    names = list(loader_dict)
    assert names.index('pgtnet_eventlog') < names.index('custom_master_loader')


def test_build_config_differs_only_in_data_fields(tmp_path):
    a = _flatten(build_config('BPIC15_1', 400, 219, run_id=1, out_dir=str(tmp_path / 'a')))
    b = _flatten(build_config('PermitLog', 60, 40, run_id=2, out_dir=str(tmp_path / 'b')))
    assert {k for k in a if a[k] != b[k]} == {
        'dataset.name', 'dataset.node_encoder_num_types', 'dataset.edge_dim', 'seed',
        'out_dir', 'run_dir'}
    # every model / optimizer / encoding field is the default config's
    with open(DEFAULT_CONFIG) as f:
        default = _flatten(yaml.safe_load(f))
    for key, value in default.items():
        if key.split('.')[0] in ('model', 'gt', 'gnn', 'optim', 'posenc_LapPE', 'posenc_RWSE'):
            if isinstance(a[key], float):        # PyYAML reads '1e-5' as a str
                value = float(value)
            assert a[key] == value, key
    assert a['train.mode'] == 'pgtnet' and a['dataset.split_mode'] == 'standard'
    assert a['optim.max_epoch'] == 600 and a['pgtnet.patience'] == 50
