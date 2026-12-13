"""The 'pgtnet' train mode: GraphGPS's `custom_train`
(graphgps/train/custom_train.py) with early stopping (SPEC Design Choice B),
plus the prediction step of PGTNet's `event-inference` mode (scripts/main.py).

Changes to `custom_train`:

- each epoch evaluates the validation set only (custom_train also evaluated
  the test set every epoch, which only served logging);
- the best epoch is the one with the lowest validation MAE (`metric_best:
  mae`, `metric_agg: argmin`, as in the PGTNet configs); only its checkpoint
  is kept (`ckpt_best` + `clean_ckpt`);
- training stops when the validation MAE has not improved for
  `cfg.pgtnet.patience` epochs, counting only epochs after the
  `cfg.optim.num_warmup_epochs` warm-up epochs; `optim.max_epoch` stays the
  upper bound and the length of the cosine schedule;
- no auto-resume and no wandb.

`predict` replaces the event-inference loop: it runs the model over a
loader and keeps each graph's `cid` and `pl`, so predictions need no
matching back to cases (PGTNet's ResultHandler.py).
"""
import logging
import time

import numpy as np
import torch
from graphgps.train.custom_train import eval_epoch, train_epoch
from torch_geometric.graphgym.checkpoint import clean_ckpt, get_ckpt_epochs, get_ckpt_path, save_ckpt
from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.register import register_train


def validate(logger, loader, model, cur_epoch):
    """Validation MAE (normalized target) of one epoch."""
    eval_epoch(logger, loader, model, split='val')
    return logger.write_epoch(cur_epoch)['mae']


@register_train('pgtnet')
def pgtnet_train(loggers, loaders, model, optimizer, scheduler):
    """Train with early stopping and keep the best checkpoint.

    Returns
    -------
    dict
        best_epoch, stopped_epoch (1-based) and curve (one dict per epoch:
        epoch, train_loss, val_mae, lr).
    """
    best_mae, best_epoch, waited = np.inf, None, 0
    curve = []
    for cur_epoch in range(cfg.optim.max_epoch):
        start = time.perf_counter()
        train_epoch(loggers[0], loaders[0], model, optimizer, scheduler,
                    cfg.optim.batch_accumulation)
        train_stats = loggers[0].write_epoch(cur_epoch)
        val_mae = validate(loggers[1], loaders[1], model, cur_epoch)
        scheduler.step()
        curve.append({'epoch': cur_epoch + 1, 'train_loss': train_stats['loss'],
                      'val_mae': val_mae, 'lr': train_stats['lr']})

        if val_mae < best_mae:
            best_mae, best_epoch, waited = val_mae, cur_epoch, 0
            save_ckpt(model, optimizer, scheduler, cur_epoch)
            clean_ckpt()                                   # keep only the best
        elif cur_epoch >= cfg.optim.num_warmup_epochs:
            waited += 1
        logging.info(f"> Epoch {cur_epoch}: took {time.perf_counter() - start:.1f}s | "
                     f"val_mae {val_mae:.4f} | best epoch {best_epoch} ({best_mae:.4f})")
        if waited >= cfg.pgtnet.patience:
            logging.info(f"No improvement for {waited} epochs after the warm-up: stopping.")
            break
    for logger in loggers:
        logger.close()
    return {'best_epoch': best_epoch + 1, 'stopped_epoch': cur_epoch + 1, 'curve': curve}


def load_best(model):
    """Load the kept checkpoint (<run_dir>/ckpt/<epoch>.ckpt) into `model`."""
    epochs = get_ckpt_epochs()
    if len(epochs) != 1:
        raise RuntimeError(f"expected one checkpoint in {cfg.run_dir}/ckpt, found {len(epochs)}")
    ckpt = torch.load(get_ckpt_path(epochs[0]), map_location=torch.device(cfg.accelerator))
    model.load_state_dict(ckpt['model_state'])
    return epochs[0] + 1


@torch.no_grad()
def predict(model, loader):
    """Case id, prefix length, normalized target and prediction of every
    graph, in loader order."""
    model.eval()
    cid, pl, y, pred = [], [], [], []
    for batch in loader:
        batch.split = 'test'
        batch.to(torch.device(cfg.accelerator))
        p, true = model(batch)
        cid += list(batch.cid)
        pl.append(batch.pl.cpu())
        y.append(true.view(-1).cpu())
        pred.append(p.view(-1).cpu())
    return cid, torch.cat(pl).numpy(), torch.cat(y).numpy(), torch.cat(pred).numpy()
