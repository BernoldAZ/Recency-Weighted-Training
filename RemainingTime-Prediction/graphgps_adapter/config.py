"""PGTNet run config: the single default config (SPEC Design Choice A) with
the data- and run-dependent fields filled in.

Also registers the config options this adapter adds to GraphGPS:

- dataset.edge_dim: edge feature size, read by the edge encoders (PGTNet
  hard-coded it per dataset name in scripts/*_edge_encoder.py);
- pgtnet.train_set: "full" or "chunk{i}of{k}" (the training graphs the
  dataset keeps);
- pgtnet.patience: early-stopping patience in epochs, counted after the
  warm-up epochs (Design Choice B).
"""
import os

from torch_geometric.graphgym.config import cfg, set_cfg
from torch_geometric.graphgym.register import register_config
from yacs.config import CfgNode as CN

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'default_config.yaml')
PATIENCE = 50


@register_config('pgtnet')
def pgtnet_cfg(cfg):
    cfg.dataset.edge_dim = 0
    cfg.pgtnet = CN()
    cfg.pgtnet.train_set = 'full'
    cfg.pgtnet.patience = PATIENCE


def build_config(log_name, num_node_types, edge_dim, run_id, out_dir, train_set='full',
                 num_epochs=None, results_root='results_per_log'):
    """Reset GraphGym's global `cfg` to the default config and fill in one run.

    Parameters
    ----------
    log_name : str
        Directory name under `results_root`; the graphs are read from its
        pgtnet/ folder.
    num_node_types, edge_dim : int
        From pgtnet/meta.json.
    run_id : int
        Seed.
    out_dir : str
        Run directory (GraphGym's out_dir and run_dir; checkpoints go to
        <out_dir>/ckpt/).
    train_set : str
        "full" or "chunk{i}of{k}".
    num_epochs : int or None
        Overrides optim.max_epoch (smoke tests only).
    results_root : str
        Folder holding the log directories.

    Returns
    -------
    CfgNode
        A copy of the filled-in global config (GraphGPS reads the global).
    """
    set_cfg(cfg)
    cfg.merge_from_file(DEFAULT_CONFIG)
    cfg.dataset.format = 'PyG-EVENTLOG'
    cfg.dataset.name = log_name
    cfg.dataset.dir = os.path.abspath(results_root)
    cfg.dataset.split_mode = 'standard'
    cfg.dataset.node_encoder_num_types = int(num_node_types)
    cfg.dataset.edge_dim = int(edge_dim)
    cfg.train.mode = 'pgtnet'
    cfg.pgtnet.train_set = train_set
    cfg.seed = int(run_id)
    cfg.out_dir = cfg.run_dir = os.path.abspath(out_dir)
    if num_epochs is not None:
        cfg.optim.max_epoch = int(num_epochs)
    return cfg.clone()
