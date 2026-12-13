"""PGTNet (Amiri Elyasi et al.) for remaining time prediction, on the pinned
GraphGPS (SPEC "PGTNet and GraphGPS").

The run follows GraphGPS's main.py in-process for one seed: reset and fill in
the config (graphgps_adapter/config.py: the single default config, Design
Choice A), create the loaders (the PyG-EVENTLOG dataset of
rt_encoding/pgtnet_graphs.py), model, optimizer and scheduler, then train
with the registered 'pgtnet' mode (early stopping, Design Choice B). The best
checkpoint is reloaded to predict the test set; predictions are
de-normalized to days with the training normalization factor.
"""
import json
import os

import numpy as np
import pandas as pd
import yaml
from graphgps.logger import create_logger
from graphgps.optimizer.extra_optimizers import ExtendedSchedulerConfig
from torch_geometric import seed_everything
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.loader import create_loader
from torch_geometric.graphgym.logger import set_printing
from torch_geometric.graphgym.model_builder import create_model
from torch_geometric.graphgym.optim import OptimizerConfig, create_optimizer, create_scheduler
from torch_geometric.graphgym.utils.comp_budget import params_count
from torch_geometric.graphgym.utils.device import auto_select_device

from chunking import select_train_rows
from graphgps_adapter.config import build_config
from graphgps_adapter.train import load_best, pgtnet_train, predict
from rt_results import write_run_results


# copied from GraphGPS main.py
def new_optimizer_config(cfg):
    return OptimizerConfig(optimizer=cfg.optim.optimizer,
                           base_lr=cfg.optim.base_lr,
                           weight_decay=cfg.optim.weight_decay,
                           momentum=cfg.optim.momentum)


# copied from GraphGPS main.py
def new_scheduler_config(cfg):
    return ExtendedSchedulerConfig(
        scheduler=cfg.optim.scheduler,
        steps=cfg.optim.steps, lr_decay=cfg.optim.lr_decay,
        max_epoch=cfg.optim.max_epoch, reduce_factor=cfg.optim.reduce_factor,
        schedule_patience=cfg.optim.schedule_patience, min_lr=cfg.optim.min_lr,
        num_warmup_epochs=cfg.optim.num_warmup_epochs,
        train_mode=cfg.train.mode, eval_period=cfg.train.eval_period)


def train_eval(log_name, run_id=1, train_set="full", results_dir=None, do_train=True,
               num_epochs=None):
    """Train PGTNet on `train_set`, evaluate the best checkpoint and write
    the result contract (see rt_results.py).

    Parameters
    ----------
    log_name : str
        Directory name under results_per_log/.
    run_id : int
        Repetition index; also the random seed.
    train_set : str
        ``"full"`` or ``"chunk{i}of{k}"``.
    results_dir : str or None
        Default: results_per_log/<log_name>/PGTNET_<train_set>_run<run_id>/.
    do_train : bool
        False: skip training and evaluate the saved best checkpoint.
    num_epochs : int or None
        Overrides optim.max_epoch (default 600; smoke tests only).

    Returns
    -------
    dict
        The content of test_results.json.
    """
    log_dir = os.path.join('results_per_log', log_name)
    if results_dir is None:
        results_dir = os.path.join(log_dir, f'PGTNET_{train_set}_run{run_id}')
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'pgtnet', 'meta.json')) as f:
        enc = json.load(f)
    with open(os.path.join(log_dir, 'pgtnet', 'train_row_case_ids.json')) as f:
        _, info = select_train_rows(log_dir, train_set, json.load(f))

    build_config(log_name, enc['num_node_types'], enc['edge_dim'], run_id, results_dir,
                 train_set=train_set, num_epochs=num_epochs)
    set_printing()
    seed_everything(cfg.seed)
    auto_select_device()
    loaders = create_loader()
    loggers = create_logger()
    model = create_model()
    optimizer = create_optimizer(model.parameters(), new_optimizer_config(cfg))
    scheduler = create_scheduler(optimizer, new_scheduler_config(cfg))
    cfg.params = params_count(model)

    best_epoch = stopped_epoch = None
    if do_train:
        out = pgtnet_train(loggers, loaders, model, optimizer, scheduler)
        best_epoch, stopped_epoch = out['best_epoch'], out['stopped_epoch']
        pd.DataFrame(out['curve']).to_csv(os.path.join(results_dir, 'training_curve.csv'),
                                          index=False)
    load_best(model)

    norm = enc['norm_factor_days']
    _, _, val_y, val_pred = predict(model, loaders[1])
    cid, pl, y, pred = predict(model, loaders[2])
    predictions = pd.DataFrame({'orig_case_id': cid, 'prefix_len': pl,
                                'y_true_days': y * norm, 'y_pred_days': pred * norm})
    info.update({'log': log_name, 'model': 'PGTNET', 'run_id': run_id,
                 'config': yaml.safe_load(cfg.dump())})
    results = write_run_results(results_dir, info, predictions,
                                float(np.abs(val_y - val_pred).mean() * norm),
                                best_epoch=best_epoch, stopped_epoch=stopped_epoch)
    print(f"PGTNET {log_name} {train_set} run{run_id}: test MAE {results['test_MAE_days']:.3f} days "
          f"(val {results['val_MAE_days']:.3f}, best epoch {best_epoch})")
    return results
