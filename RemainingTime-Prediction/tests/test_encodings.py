"""Model encodings of Phase 3 (Tasks 9-11): DALSTM, ProcessTransformer, GGNN.

Shared requirements (todo.md, Phase 3): same rows per split as
prefixes.parquet and the same y_days after de-normalization; fitted on the
training set only, test-only activities / categories map to UNK or zeros.
Hand-checked values on a tiny hand-made log."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import ACT, CASE_ID, TEST_ONLY_ACT, TEST_ONLY_RESOURCE, TS, make_synthetic_log
from create_general_data import construct_datasets
from rt_encoding import dalstm_tensors, ggnn_graphs, pt_tensors
from rt_encoding.ggnn_graphs import width_options
from rt_encoding.prefixes import build_prefix_table
from rt_encoding.pt_tensors import pad_sequences
from TRAIN_EVAL_DALSTM import PrefixWindows

META = {'case_id': CASE_ID, 'act_label': ACT, 'timestamp': TS}
T0 = pd.Timestamp('2020-01-06', tz='UTC')       # a Monday
H, D = pd.Timedelta(hours=1), pd.Timedelta(days=1)


def _hand_log():
    """Train cases c1 (A B A C), c2 (B B C B), c4 (A B C D, day gaps); val
    case v1; test case t1 with the unseen activity Z and resource rX."""
    cases = [
        ('c1', 'train', T0, [('A', 0 * H), ('B', 2 * H), ('A', 5 * H), ('C', 6 * H)]),
        ('c2', 'train', T0 + D, [('B', 0 * H), ('B', 1 * H), ('C', 3 * H), ('B', 4 * H)]),
        ('c4', 'train', T0 + 2 * D, [('A', 0 * D), ('B', 1.5 * D), ('C', 4 * D), ('D', 4.2 * D)]),
        ('v1', 'val', T0 + 10 * D, [('A', 0 * H), ('C', 1 * H), ('D', 2 * H)]),
        ('t1', 'test', T0 + 20 * D, [('Z', 0 * H), ('A', 1 * H), ('B', 2 * H)]),
    ]
    rows = []
    for cid, split, start, evs in cases:
        for k, (a, dt) in enumerate(evs):
            rows.append({CASE_ID: cid, ACT: a, TS: start + dt, 'split': split,
                         'org:resource': 'rX' if cid == 't1' else f'r{k % 2}'})
    events = pd.DataFrame(rows)
    return events, build_prefix_table(events, CASE_ID, TS)


# ----------------------------------------------------------------- hand-made

def test_dalstm_hand_values(tmp_path):
    events, prefixes = _hand_log()
    info = dalstm_tensors.build(events, prefixes, META, str(tmp_path), ['org:resource'])
    data = torch.load(tmp_path / 'data.pt')
    X = data['X'].numpy()
    # 4 time columns + activities {A,B,C,D} + resources {r0,r1}
    assert info['input_size'] == 4 + 4 + 2 and info['max_len'] == 3
    # Maxima over the events of the train prefixes (events 0..2 of each
    # train case): since_start 4 d and since_last 2.5 d (c4, event 2, a
    # Sunday -> weekday + 1 = 7).
    c1 = np.flatnonzero(events[CASE_ID] == 'c1')
    c4 = np.flatnonzero(events[CASE_ID] == 'c4')
    max_start, max_last = 4 * 86400, 2.5 * 86400
    assert X[c1[2], 0] == pytest.approx(5 * 3600 / max_start)
    assert X[c1[1], 1] == pytest.approx(2 * 3600 / max_last)
    assert X[c4[2], 0] == pytest.approx(1.0) and X[c4[2], 1] == pytest.approx(1.0)
    assert X[c1[0], 3] == pytest.approx(1 / 7)                  # Monday + 1 over Sunday + 1
    # one-hot of the activity A for c1's first event
    np.testing.assert_array_equal(X[c1[0], 4:8], [1, 0, 0, 0])
    # unseen activity Z and resource rX -> all zeros
    t1 = np.flatnonzero(events[CASE_ID] == 't1')
    assert X[t1[0], 4:].sum() == 0


def test_dalstm_window_is_pre_padded():
    X = torch.arange(1, 13, dtype=torch.float).reshape(6, 2)
    split = {'first': torch.tensor([0, 2]), 'prefix_len': torch.tensor([2, 4]),
             'y_days': torch.tensor([1.0, 2.0])}
    windows = PrefixWindows(X, split, max_len=3)
    w0, _ = windows[0]
    torch.testing.assert_close(w0, torch.tensor([[0., 0.], [1., 2.], [3., 4.]]))
    w1, _ = windows[1]                                   # truncated: last 3 events
    torch.testing.assert_close(w1, X[3:6])


def test_pad_sequences_matches_keras_defaults():
    # Keras: padding='pre', truncating='pre', value=0, dtype int32
    out = pad_sequences([[1, 2], [3, 4, 5, 6], [], [7]], maxlen=3)
    np.testing.assert_array_equal(out, [[0, 1, 2], [4, 5, 6], [0, 0, 0], [0, 0, 7]])
    assert out.dtype == np.int32


def test_pt_hand_values(tmp_path):
    events, prefixes = _hand_log()
    info = pt_tensors.build(events, prefixes, META, str(tmp_path))
    data = torch.load(tmp_path / 'data.pt')
    vocab = info['x_word_dict']
    assert vocab['[PAD]'] == 0 and vocab['[UNK]'] == 1 and 'z' not in vocab
    assert info['max_len'] == 3 + 1

    tr = data['train']
    pre = prefixes[prefixes['split'] == 'train'].reset_index(drop=True)
    i2 = pre.index[(pre['orig_case_id'] == 'c4') & (pre['prefix_len'] == 2)][0]
    i3 = pre.index[(pre['orig_case_id'] == 'c4') & (pre['prefix_len'] == 3)][0]
    np.testing.assert_array_equal(tr['token_x'][i3].numpy(),
                                  [0, vocab['a'], vocab['b'], vocab['c']])
    y = tr['y'].numpy().ravel() * info['y_scale'] + info['y_mean']
    np.testing.assert_allclose(y[[i2, i3]], [2, 0], atol=1e-5)     # floor(2.7), floor(0.2)

    # Time features (recent, latest, time_passed) in whole days: c1 and c2
    # only have gaps of hours (all 0); c4 prefix 2 = (0, 1, 1), prefix 3 =
    # (4, 2, 3). Standardized with the train-prefix mean / std.
    raw = np.zeros((len(pre), 3))
    raw[i2], raw[i3] = [0, 1, 1], [4, 2, 3]
    expected = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    np.testing.assert_allclose(tr['time_x'].numpy(), expected, rtol=1e-5)
    # The test-only activity Z is UNK
    assert data['test']['token_x'][0, -2].item() == vocab['[UNK]']


def test_ggnn_hand_values(tmp_path):
    events, prefixes = _hand_log()
    info = ggnn_graphs.build(events, prefixes, META, str(tmp_path))
    data = torch.load(tmp_path / 'data.pt')
    X, w = data['X'].numpy(), data['edge_w'].numpy()
    assert info['n_activities'] == 4 and info['n_features'] == 9

    idx = {c: np.flatnonzero(events[CASE_ID] == c) for c in ['c1', 'c2', 't1']}
    np.testing.assert_array_equal(w[idx['c1'][:3]], [1, -1, 1])     # A>B new, B>A seen, A>C new
    np.testing.assert_array_equal(w[idx['c2'][:3]], [0, 1, -1])     # B>B same, B>C new, C>B seen
    assert X[idx['t1'][0], :4].sum() == 0                            # Z -> zeros
    np.testing.assert_array_equal(X[idx['c1'], 4], [1, 2, 3, 4])    # position j+1

    train = events[events['split'] == 'train']
    t = train[TS]
    since_last = (t - t.groupby(train[CASE_ID]).shift()).dt.total_seconds().fillna(0)
    assert info['divisor'] == pytest.approx(since_last.mean())
    y_days = prefixes.loc[prefixes['split'] == 'train', 'y_days']
    assert info['divisor_rt'] == pytest.approx(y_days.mean() * 86400)


@pytest.mark.parametrize('n_features, n_activities, expected', [
    (20, 15, [40, 60, 80, 100]),
    (54, 49, [60, 80, 100]),        # PermitLog
    (95, 90, [120, 140]),           # only 100 would remain -> wide pair
    (264, 259, [280, 300]),         # BPIC15_1
])
def test_ggnn_width_options(n_features, n_activities, expected):
    assert width_options(n_features, n_activities) == expected


def test_dalstm_config_attributes():
    assert dalstm_tensors.event_attributes('BPIC15_1') == ['org:resource', 'monitoringResource']
    assert dalstm_tensors.event_attributes('DomesticDeclarations') == ['org:resource', 'org:role']
    assert 'Diagnose' in dalstm_tensors.event_attributes('Sepsis')
    for log in ['PermitLog', 'PrepaidTravelCost', 'RequestForPayment']:
        assert dalstm_tensors.event_attributes(log) == ['org:resource', 'org:role']
    assert dalstm_tensors.event_attributes('SomeNewLog') is None


# ----------------------------------------------------------- synthetic log

@pytest.fixture(scope='module')
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp('enc')
    log_path = root / 'synth.csv'
    make_synthetic_log().to_csv(log_path, index=False)
    construct_datasets(str(log_path), 'synth', root_dir=str(root), plot=False,
                       dalstm_attributes=['org:resource'])
    log_dir = root / 'results_per_log' / 'synth'
    return log_dir, pd.read_parquet(log_dir / 'prefixes.parquet'), pd.read_pickle(log_dir / 'events.pkl')


@pytest.mark.parametrize('enc', ['dalstm', 'pt', 'ggnn'])
def test_rows_and_targets_match_prefix_table(built, enc):
    log_dir, prefixes, _ = built
    data = torch.load(log_dir / enc / 'data.pt')
    meta = json.loads((log_dir / enc / 'meta.json').read_text())
    for split in ['train', 'val', 'test']:
        pre = prefixes[prefixes['split'] == split]
        d = data[split]
        assert d['orig_case_id'] == pre['orig_case_id'].astype(str).tolist()
        np.testing.assert_array_equal(d['prefix_len'].numpy(), pre['prefix_len'].to_numpy())
        np.testing.assert_allclose(d['y_days'].numpy(), pre['y_days'].to_numpy(), rtol=1e-5)
        if enc == 'ggnn':
            np.testing.assert_allclose(d['y'].numpy() * meta['divisor_rt'] / 86400,
                                       pre['y_days'].to_numpy(), rtol=1e-4)
        if enc == 'pt':     # whole-day target: floor of the exact remaining time
            y = d['y'].numpy().ravel() * meta['y_scale'] + meta['y_mean']
            assert np.all(y <= pre['y_days'].to_numpy() + 1e-3)
            assert np.all(y > pre['y_days'].to_numpy() - 1 - 1e-3)
    assert data['train_row_case_ids'] == data['train']['orig_case_id']


def test_test_only_values_map_to_unk_or_zeros(built):
    log_dir, prefixes, events = built
    ev = events.reset_index(drop=True)
    z_rows = np.flatnonzero((ev[ACT] == TEST_ONLY_ACT).to_numpy())
    assert len(z_rows) and (ev.loc[z_rows, 'split'] == 'test').all()

    dal = torch.load(log_dir / 'dalstm' / 'data.pt')['X'].numpy()
    # DALSTM: columns after the 4 time features are one-hots (5 acts + 3 resources)
    assert dal.shape[1] == 4 + 5 + 3
    assert dal[z_rows, 4:].sum() == 0            # 'Z' and 'r9' both unseen
    assert (ev.loc[z_rows, 'org:resource'] == TEST_ONLY_RESOURCE).all()

    ggnn_X = torch.load(log_dir / 'ggnn' / 'data.pt')['X'].numpy()
    assert ggnn_X[z_rows, :5].sum() == 0

    pt = torch.load(log_dir / 'pt' / 'data.pt')
    pt_meta = json.loads((log_dir / 'pt' / 'meta.json').read_text())
    assert TEST_ONLY_ACT.lower() not in pt_meta['x_word_dict']
    assert (pt['test']['token_x'] == 1).any()   # [UNK]


def test_dalstm_normalized_on_train_prefixes(built):
    log_dir, prefixes, events = built
    X = torch.load(log_dir / 'dalstm' / 'data.pt')['X'].numpy()
    train = torch.load(log_dir / 'dalstm' / 'data.pt')['train']
    rows = np.concatenate([np.arange(f, f + n) for f, n in
                           zip(train['first'].numpy(), train['prefix_len'].numpy())])
    assert X[rows].max(axis=0).max() == pytest.approx(1.0)
    assert X[rows].max() <= 1 + 1e-6
