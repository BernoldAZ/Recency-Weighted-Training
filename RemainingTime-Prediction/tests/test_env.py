"""The Docker environment provides everything the RT models need (Task 1)."""
import torch


def test_graphgps_and_registries_import():
    import graphgps  # noqa: F401  (registers GraphGPS' own modules)
    from torch_geometric.graphgym import register
    assert 'custom' in register.train_dict              # GraphGPS' train loop
    assert 'GPSModel' in register.network_dict
    assert 'TypeDictNode' in register.node_encoder_dict


def test_ax_managed_loop_import():
    from ax.service.managed_loop import optimize  # noqa: F401  (used by the GGNN search)


def test_gated_graph_conv_forward_on_cpu():
    from torch_geometric.nn import GatedGraphConv, global_mean_pool
    conv = GatedGraphConv(8, num_layers=2)
    x = torch.randn(4, 5)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
    out = global_mean_pool(conv(x, edge_index), batch=None)
    assert out.shape == (1, 8)


def test_no_tensorflow_installed():
    import importlib.util
    assert importlib.util.find_spec('tensorflow') is None
