"""The two PGTNet edge encoders, ported from scripts/linear_edge_encoder.py
and scripts/two_layer_linear_edge_encoder.py.

Change: the input size is `cfg.dataset.edge_dim` (pgtnet/meta.json) instead
of a value hard-coded per dataset name.

'TwoLayerLinearEdge' is new to GraphGPS and registered normally.
'LinearEdge' already exists in GraphGPS (PGTNet replaced that file in its
GraphGPS clone), so its registry entry is replaced by this port, which keeps
GraphGPS's MNIST / CIFAR10 case.
"""
import torch
from torch_geometric.graphgym import cfg
from torch_geometric.graphgym.register import edge_encoder_dict, register_edge_encoder


def _in_dim():
    if cfg.dataset.edge_dim:
        return cfg.dataset.edge_dim
    raise ValueError("cfg.dataset.edge_dim is not set (graphgps_adapter.config.build_config)")


# ported from scripts/linear_edge_encoder.py
class LinearEdgeEncoder(torch.nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        if cfg.dataset.name in ['MNIST', 'CIFAR10']:
            self.in_dim = 1
        else:
            self.in_dim = _in_dim()
        self.encoder = torch.nn.Linear(self.in_dim, emb_dim)

    def forward(self, batch):
        batch.edge_attr = self.encoder(batch.edge_attr.view(-1, self.in_dim))
        return batch


edge_encoder_dict['LinearEdge'] = LinearEdgeEncoder


# ported from scripts/two_layer_linear_edge_encoder.py
@register_edge_encoder('TwoLayerLinearEdge')
class TwoLayerLinearEdgeEncoder(torch.nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.in_dim = _in_dim()
        self.encoder1 = torch.nn.Linear(self.in_dim, int((emb_dim + self.in_dim) / 2))
        self.encoder2 = torch.nn.Linear(int((emb_dim + self.in_dim) / 2), emb_dim)

    def forward(self, batch):
        batch.edge_attr = self.encoder1(batch.edge_attr.view(-1, self.in_dim))
        batch.edge_attr = self.encoder2(batch.edge_attr)
        return batch
