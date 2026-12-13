"""PGTNet graph encoding (Task 13): rows and targets match the prefix table,
graphs equal the original GTconvertor.graph_conversion_func output when it is
given the same training statistics, unseen values map to UNK / zeros."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import OneHotEncoder

from conftest import ACT, CASE_ID, TEST_ONLY_ACT, TEST_ONLY_RESOURCE, TS, make_synthetic_log
from create_general_data import construct_datasets
from rt_encoding import pgtnet_graphs
from rt_encoding.prefixes import build_prefix_table

LC = 'lifecycle:transition'
T0 = pd.Timestamp('2020-01-06 08:30', tz='UTC')        # a Monday
H, D = pd.Timedelta(hours=1), pd.Timedelta(days=1)
ATTRS = {'event_attributes': ['org:resource'], 'event_num_att': ['amount'],
         'case_attributes': ['case:Type'], 'case_num_att': ['case:Budget']}
SYNTH_ATTRS = ATTRS


def _hand_log():
    """Train cases c1 (A B A B C), c2 (B B C B), c4 (A B C D); val case v1;
    test case t1 with the unseen activity Z, resource rX and type 'bronze'."""
    cases = [
        ('c1', 'train', T0, 'gold', 100., [('A', 0 * H), ('B', 2 * H), ('A', 5 * H), ('B', 6 * H), ('C', 9 * H)]),
        ('c2', 'train', T0 + D, 'silver', 300., [('B', 0 * H), ('B', 1 * H), ('C', 3 * H), ('B', 4 * H)]),
        ('c4', 'train', T0 + 2 * D, 'gold', np.nan, [('A', 0 * D), ('B', 1.5 * D), ('C', 4 * D), ('D', 4.2 * D)]),
        ('v1', 'val', T0 + 10 * D, 'silver', 200., [('A', 0 * H), ('C', 1 * H), ('D', 2 * H)]),
        ('t1', 'test', T0 + 20 * D, 'bronze', 900., [('Z', 0 * H), ('A', 1 * H), ('B', 2 * H)]),
    ]
    rows = []
    for cid, split, start, typ, budget, evs in cases:
        for k, (a, dt) in enumerate(evs):
            rows.append({CASE_ID: cid, ACT: a, LC: 'complete', TS: start + dt, 'split': split,
                         'org:resource': 'rX' if cid == 't1' else (np.nan if k == 3 else f'r{k % 2}'),
                         'amount': np.nan if k == 2 else float(10 * (k + 1)),
                         'case:Type': typ, 'case:Budget': budget})
    events = pd.DataFrame(rows)
    prefixes = build_prefix_table(events, CASE_ID, TS)
    train = events[events['split'] == 'train']
    g = train.groupby(CASE_ID)[TS]
    meta = {'case_id': CASE_ID, 'act_label': ACT, 'timestamp': TS,
            'norm_factor_days': float((g.max() - g.min()).dt.total_seconds().max() / 86400)}
    return events, prefixes, meta


def _canonical(graph):
    """Graph as {node types} and {(src type, tgt type): edge_attr}: equal for
    graphs that only differ in node order."""
    types = graph.x.view(-1).tolist()
    edges = {(types[s], types[t]): graph.edge_attr[e].numpy()
             for e, (s, t) in enumerate(graph.edge_index.t().tolist())}
    return sorted(types), edges


# ----------------------------------------------------------------- hand-made

def test_matches_original_graph_conversion(tmp_path):
    """Every train and val prefix of the hand log equals the original
    graph_conversion_func output, given our training statistics."""
    from pm4py.objects.log.obj import Event, EventLog, Trace
    from GTconvertor import graph_conversion_func

    events, prefixes, meta = _hand_log()
    stats = pgtnet_graphs.fit_stats(events, meta, ATTRS)
    pgtnet_graphs.build(events, prefixes, meta, str(tmp_path), ATTRS)

    # The same cases as a pm4py log (case attributes without 'case:').
    log = EventLog()
    for cid, case in events[events['split'] != 'test'].groupby(CASE_ID, sort=False):
        trace = Trace(attributes={'concept:name': cid, 'Type': case['case:Type'].iloc[0],
                                  'Budget': case['case:Budget'].iloc[0]})
        for _, r in case.iterrows():
            trace.append(Event({k: r[k] for k in [ACT, LC, TS, 'org:resource', 'amount']}))
        log.append(trace)

    def encoder(categories):
        return OneHotEncoder(handle_unknown='ignore').fit(np.array(categories).reshape(-1, 1))

    (cmin, cmax, cavg), = stats['case_num_stats']
    (emin, emax, eavg), = stats['event_num_stats']
    _, _, original = graph_conversion_func(
        log, [], 0, [], ['Type'], [encoder(c) for c in stats['case_categories']],
        ['Budget'], [cmin], [cmax], ['org:resource'], ['amount'],
        True, stats['norm_factor_days'], stats['node_class_dict'], stats['edge_dim'],
        stats['max_case_df'], stats['sorted_starts'], stats['sorted_ends'],
        stats['max_active_cases'], [encoder(c) for c in stats['event_categories']],
        [emin], [emax], [cavg], [eavg])

    ours = [g for split in ['train', 'val']
            for g in pgtnet_graphs.load_split(tmp_path, split)]
    assert len(original) == 3 + 2 + 2 + 1                       # c1, c2, c4, v1
    assert [(g.cid, g.pl) for g in ours] == [(g.cid, g.pl) for g in original]
    for a, b in zip(ours, original):
        na, ea = _canonical(a)
        nb, eb = _canonical(b)
        assert na == nb, a.cid
        assert ea.keys() == eb.keys(), (a.cid, a.pl)
        for key in ea:
            np.testing.assert_allclose(ea[key], eb[key], rtol=1e-5, atol=1e-6, err_msg=f'{a.cid} {a.pl} {key}')
        assert float(a.y) == pytest.approx(float(b.y), rel=1e-6)


def test_hand_checked_prefix(tmp_path):
    """c1 prefix of length 4 (A B A B): nodes A, B; edges A->B (twice) and
    B->A (once); hand-computed special features."""
    events, prefixes, meta = _hand_log()
    stats = pgtnet_graphs.fit_stats(events, meta, ATTRS)
    info = pgtnet_graphs.build(events, prefixes, meta, str(tmp_path), ATTRS)
    norm = meta['norm_factor_days']
    assert norm == pytest.approx(4.2)                          # c4 lasts 4.2 days
    # max_case_df: c1 has A->B twice
    assert stats['max_case_df'] == 2
    # vocab: A, B, C (+ UNK); D is only ever a last event
    assert info['num_node_types'] == 4
    # 7 special + Type {gold, silver} + Budget + resource {r0, r1} + amount
    assert info['edge_dim'] == 7 + 2 + 1 + 2 + 1

    g = next(g for g in pgtnet_graphs.load_split(tmp_path, 'train') if g.cid == 'c1' and g.pl == 4)
    assert g.x.view(-1).tolist() == [0, 1]                     # A, B in first-appearance order
    assert g.edge_index.t().tolist() == [[0, 1], [1, 0]]
    ab, ba = g.edge_attr.numpy()
    h = 1 / 24 / norm
    # A->B: 2 occurrences (0->1: 2 h, 2->3: 1 h), last one ends at the last event
    np.testing.assert_allclose(ab[:3], [2 / 2, 1 * h, 3 * h], rtol=1e-5)
    np.testing.assert_allclose(ab[3], 6 * h, rtol=1e-5)        # since case start
    np.testing.assert_allclose(ab[4], (14.5) / 24, rtol=1e-5)  # 08:30 + 6 h
    np.testing.assert_allclose(ab[5], (0 + 14.5 / 24) / 7, rtol=1e-5)
    # B->A: 1 occurrence (1->2: 3 h), not at the last event -> temporal 0
    np.testing.assert_allclose(ba[:6], [1 / 2, 3 * h, 3 * h, 0, 0, 0], atol=1e-6)
    # case part: gold, Budget (100 - 100) / (300 - 100); event part of the target
    # (event 3 of c1: resource NaN -> zeros, amount 40 over train min 10 / max 50)
    np.testing.assert_allclose(ab[7:], [1, 0, 0, 0, 0, 0.75], atol=1e-6)
    # B->A targets event 2 (resource r0, amount NaN -> train average)
    amounts = events.loc[events['split'] == 'train', 'amount'].dropna()
    np.testing.assert_allclose(ba[10:], [1, 0, (amounts.mean() - 10) / 40], atol=1e-6)
    assert float(g.y) * norm == pytest.approx(3 / 24)


def test_unseen_values_map_to_unk_and_zeros(tmp_path):
    events, prefixes, meta = _hand_log()
    info = pgtnet_graphs.build(events, prefixes, meta, str(tmp_path), ATTRS)
    unk = info['num_node_types'] - 1
    g = next(g for g in pgtnet_graphs.load_split(tmp_path, 'test') if g.pl == 2)   # Z A
    assert g.x.view(-1).tolist() == [unk, 0]
    edge = g.edge_attr.numpy()[0]
    np.testing.assert_array_equal(edge[7:9], [0, 0])            # Type 'bronze' unseen
    np.testing.assert_array_equal(edge[10:12], [0, 0])          # resource rX unseen


def test_config_attributes():
    attrs = pgtnet_graphs.attributes('BPIC15_1')
    assert attrs['event_attributes'] == ['org:resource', 'monitoringResource']
    assert attrs['case_num_att'] == ['case:SUMleges']
    assert pgtnet_graphs.attributes('DomesticDeclarations')['case_num_att'] == ['case:Amount']
    assert pgtnet_graphs.attributes('PermitLog')['case_attributes'][0] == 'case:OrganizationalEntity'
    assert pgtnet_graphs.attributes('UnknownLog') is None


# ------------------------------------------------------------ synthetic log

@pytest.fixture(scope='module')
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp('pgt')
    log_path = root / 'synth.csv'
    make_synthetic_log().to_csv(log_path, index=False)
    construct_datasets(str(log_path), 'synth', root_dir=str(root), plot=False,
                       dalstm_attributes=['org:resource'], pgtnet_attributes=SYNTH_ATTRS)
    log_dir = root / 'results_per_log' / 'synth'
    return log_dir, pd.read_parquet(log_dir / 'prefixes.parquet')


def test_graphs_match_prefix_table(built):
    log_dir, prefixes = built
    meta = json.loads((log_dir / 'pgtnet' / 'meta.json').read_text())
    for split in ['train', 'val', 'test']:
        pre = prefixes[prefixes['split'] == split]
        graphs = pgtnet_graphs.load_split(log_dir / 'pgtnet', split)
        assert len(graphs) == len(pre) == meta['n_graphs'][split]
        assert [g.cid for g in graphs] == pre['orig_case_id'].astype(str).tolist()
        assert [int(g.pl) for g in graphs] == pre['prefix_len'].tolist()
        y = np.array([float(g.y) for g in graphs]) * meta['norm_factor_days']
        np.testing.assert_allclose(y, pre['y_days'].to_numpy(), rtol=1e-5, atol=1e-6)
        assert all(g.edge_attr.shape[1] == meta['edge_dim'] for g in graphs)


def test_synthetic_test_only_values(built):
    log_dir, _ = built
    meta = json.loads((log_dir / 'pgtnet' / 'meta.json').read_text())
    unk = meta['num_node_types'] - 1
    assert meta['num_node_types'] == 5 + 1                      # A-E + UNK
    test = pgtnet_graphs.load_split(log_dir / 'pgtnet', 'test')
    assert any(unk in g.x.view(-1).tolist() for g in test)
    train = pgtnet_graphs.load_split(log_dir / 'pgtnet', 'train')
    assert all(unk not in g.x.view(-1).tolist() for g in train)
    # the resource one-hot (after 7 special + Type {gold, silver} + Budget)
    # has the 3 training resources only: r9 is unseen
    assert meta['edge_dim'] == 7 + 2 + 1 + 3 + 1
