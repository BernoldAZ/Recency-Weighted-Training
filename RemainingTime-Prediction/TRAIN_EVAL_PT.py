"""ProcessTransformer (Bukhsh et al.) for remaining time prediction.

Ported from baselines/processtransformer/ProcessTransformer.py: `LogCoshLoss`,
`PTModel`, `set_optimizer`, `train_model` and the inference of `test_model`
are kept as in the original, with the settings of its `main()` (batch 12,
embedding 36, 4 heads, feed-forward 64, time projection 32, last layer 128,
dropout 0.1, Adam lr 1e-3 eps 1e-7, LogCosh loss, ReduceLROnPlateau(factor
0.5), max 100 epochs, patience 20). Changes: the shared `train_eval`
signature, seed = run_id, the run directory, a training curve, and the
holdout data of rt_encoding/pt_tensors.py (no cross-validation, no
TensorFlow).

Predictions are de-standardized to (whole) days as in the original and
scored against the exact remaining time `y_days`.
"""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_value_
from torch.utils.data import DataLoader, Subset, TensorDataset

from chunking import select_train_rows
from rt_results import write_run_results

# Hyperparameters of the original main()
TRAINING_BATCH_SIZE = 12
EVALUATION_BATCH_SIZE = 12
EMBED_DIM = 36
NUM_HEADS = 4
FF_DIM = 64
TEMP_SIZE = 32
LAST_SIZE = 128
DROPOUT = True
DROP_PROB = 0.1
MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 0
CLIP_GRAD_NORM = False
CLIP_VALUE = 1.0
OPTIMIZER_TYPE = 'Adam'
BASE_LR = 0.001
EPS = 1e-7
WEIGHT_DECAY = 0.0

CHECKPOINT = 'best_model.pt'


# copied from baselines/processtransformer/ProcessTransformer.py
class LogCoshLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_t, y_prime_t):
        ey_t = y_t - y_prime_t
        return torch.mean(torch.log(torch.cosh(ey_t + 1e-12)))


# copied from baselines/processtransformer/ProcessTransformer.py
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# copied from baselines/processtransformer/ProcessTransformer.py
class PTModel(nn.Module):
    def __init__(self, max_len=None, vocab_size=None, embed_dim=None,
                 num_heads=None, ff_dim=None, temp_proj_size=None,
                 last_layer_size=None, dropout=True, p_fix=0.1):
        super(PTModel, self).__init__()
        self.dropout = dropout
        self.max_len = max_len
        self.att = nn.TransformerEncoderLayer(d_model=embed_dim,
                                              nhead=num_heads,
                                              dim_feedforward=ff_dim,
                                              dropout=p_fix,
                                              layer_norm_eps=1e-6,
                                              batch_first=True)
        self.token_emb = nn.Embedding(num_embeddings=vocab_size,
                                      embedding_dim=embed_dim)
        self.pos_emb = nn.Embedding(num_embeddings=max_len,
                                    embedding_dim=embed_dim)
        self.linear1 = nn.Linear(3, temp_proj_size) # handle temporal features
        self.dropout_layer = nn.Dropout(p=p_fix)
        self.linear2 = nn.Linear(temp_proj_size+embed_dim, last_layer_size)
        self.linear3 = nn.Linear(last_layer_size, 1)

    def forward(self, x, x_t):
        #maxlen = x.size(1)  # Get the maximum sequence length
        positions = torch.arange(0, self.max_len,
                                 dtype=torch.long, device=x.device)
        positions = self.pos_emb(positions)  # Lookup position embeddings
        x = self.token_emb(x)  # Lookup token embeddings
        x = x + positions
        x = self.att(x) # self-attention (Transformer Block)
        x = torch.mean(x, dim=1) # global average pooling
        x_t = self.linear1(x_t)
        x_t = F.relu(x_t)
        x = torch.cat((x, x_t), dim=1)
        if self.dropout:
            x = self.dropout_layer(x)
        x = self.linear2(x)
        x = F.relu(x)
        if self.dropout:
            x = self.dropout_layer(x)
        yhat = self.linear3(x)
        return yhat


# copied from baselines/processtransformer/ProcessTransformer.py
def set_optimizer (model, optimizer_type, base_lr, eps, weight_decay):
    if optimizer_type == 'NAdam':
        optimizer = optim.NAdam(model.parameters(), lr=base_lr, eps=eps,
                                weight_decay=weight_decay)
    elif optimizer_type == 'AdamW':
        optimizer = optim.AdamW(model.parameters(), lr=base_lr, eps=eps,
                                weight_decay=weight_decay)
    elif optimizer_type == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=base_lr, eps=eps,
                               weight_decay=weight_decay)
    return optimizer


# ported from baselines/processtransformer/ProcessTransformer.py::train_model;
# returns the epoch of the best checkpoint, the last epoch run and the
# validation curve.
def train_model(model=None, train_loader=None, val_loader=None, criterion=None,
                optimizer=None, scheduler=None, device=None, num_epochs=None,
                early_patience=None, min_delta=None, clip_grad_norm=None,
                clip_value=None, checkpoint_path=None):
    #Training loop
    current_patience = 0
    best_valid_loss = float('inf')
    best_epoch, curve = None, []
    for epoch in range(num_epochs):
        # training
        model.train()
        for batch in train_loader:
            # Forward pass
            token_x_batch, time_x_batch, y_batch = batch
            token_x_batch = token_x_batch.to(device).long()
            time_x_batch = time_x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad() # Resets the gradients
            outputs = model(token_x_batch, time_x_batch)
            loss = criterion(outputs, y_batch)
            # Backward pass and optimization
            loss.backward()
            if clip_grad_norm: # if True: clips gradient at specified value
                clip_grad_value_(model.parameters(), clip_value=clip_value)
            optimizer.step()
        # Validation
        model.eval()
        with torch.no_grad():
            total_valid_loss = 0
            for batch in val_loader:
                token_x_batch, time_x_batch, y_batch = batch
                token_x_batch = token_x_batch.to(device).long()
                time_x_batch = time_x_batch.to(device)
                y_batch = y_batch.to(device)
                outputs = model(token_x_batch, time_x_batch)
                valid_loss = criterion(outputs, y_batch)
                total_valid_loss += valid_loss.item()
            average_valid_loss = total_valid_loss / len(val_loader)
        # print the results
        print(f'Epoch {epoch + 1}/{num_epochs}, Loss: {loss.item()}, Validation Loss: {average_valid_loss}')
        curve.append({'epoch': epoch + 1, 'train_loss_last_batch': loss.item(),
                      'val_loss': average_valid_loss})
        # save the best model
        if average_valid_loss < best_valid_loss - min_delta:
            best_valid_loss = average_valid_loss
            current_patience = 0
            best_epoch = epoch + 1
            checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': loss.item(),
            'best_valid_loss': best_valid_loss
            }
            torch.save(checkpoint, checkpoint_path)
        else:
            current_patience += 1
            # Check for early stopping
            if current_patience >= early_patience:
                print('Early stopping: Val loss has not improved for {} epochs.'.format(early_patience))
                break

        # Update learning rate if there is any scheduler
        if scheduler is not None:
           scheduler.step(average_valid_loss)
    return best_epoch, epoch + 1, curve


def predict_days(model, loader, device, y_mean, y_scale):
    """De-standardized predictions in days, in loader order (inference of
    `test_model`: y_scaler.inverse_transform)."""
    model.eval()
    out = []
    with torch.no_grad():
        for token_x, time_x, _ in loader:
            out.append(model(token_x.to(device).long(), time_x.to(device)).cpu())
    return torch.cat(out).numpy().ravel() * y_scale + y_mean


def _dataset(split_data):
    return TensorDataset(split_data['token_x'], split_data['time_x'], split_data['y'])


def train_eval(log_name, run_id=1, train_set="full", results_dir=None, do_train=True,
               num_epochs=None):
    """Train ProcessTransformer on `train_set`, evaluate the best checkpoint
    and write the result contract (see rt_results.py).

    Parameters
    ----------
    log_name : str
        Directory name under results_per_log/.
    run_id : int
        Repetition index; also the random seed.
    train_set : str
        ``"full"`` or ``"chunk{i}of{k}"``.
    results_dir : str or None
        Default: results_per_log/<log_name>/PT_<train_set>_run<run_id>/.
    do_train : bool
        False: skip training and evaluate the saved best checkpoint.
    num_epochs : int or None
        Cap on the number of epochs (default MAX_EPOCHS).

    Returns
    -------
    dict
        The content of test_results.json.
    """
    log_dir = os.path.join('results_per_log', log_name)
    if results_dir is None:
        results_dir = os.path.join(log_dir, f'PT_{train_set}_run{run_id}')
    os.makedirs(results_dir, exist_ok=True)
    checkpoint_path = os.path.join(results_dir, CHECKPOINT)
    set_random_seed(run_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(os.path.join(log_dir, 'pt', 'meta.json')) as f:
        enc = json.load(f)
    data = torch.load(os.path.join(log_dir, 'pt', 'data.pt'))

    rows, info = select_train_rows(log_dir, train_set, data['train_row_case_ids'])
    info.update({'log': log_name, 'model': 'PT', 'run_id': run_id})
    train_loader = DataLoader(Subset(_dataset(data['train']), rows.tolist()),
                              batch_size=TRAINING_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(_dataset(data['val']), batch_size=TRAINING_BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(_dataset(data['test']), batch_size=EVALUATION_BATCH_SIZE, shuffle=False)

    model = PTModel(max_len=enc['max_len'], vocab_size=enc['vocab_size'],
                    embed_dim=EMBED_DIM, num_heads=NUM_HEADS,
                    ff_dim=FF_DIM, temp_proj_size=TEMP_SIZE,
                    last_layer_size=LAST_SIZE, dropout=DROPOUT,
                    p_fix=DROP_PROB).to(device)
    best_epoch = stopped_epoch = None
    if do_train:
        criterion = LogCoshLoss()
        optimizer = set_optimizer(model, OPTIMIZER_TYPE, BASE_LR, EPS, WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5)
        best_epoch, stopped_epoch, curve = train_model(
            model=model, train_loader=train_loader, val_loader=val_loader,
            criterion=criterion, optimizer=optimizer, scheduler=scheduler,
            device=device, num_epochs=num_epochs or MAX_EPOCHS,
            early_patience=EARLY_STOP_PATIENCE, min_delta=EARLY_STOP_MIN_DELTA,
            clip_grad_norm=CLIP_GRAD_NORM, clip_value=CLIP_VALUE,
            checkpoint_path=checkpoint_path)
        pd.DataFrame(curve).to_csv(os.path.join(results_dir, 'training_curve.csv'), index=False)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if best_epoch is None:
        best_epoch = checkpoint['epoch']

    scale = (enc['y_mean'], enc['y_scale'])
    val_pred = predict_days(model, val_loader, device, *scale)
    val_mae = float(np.abs(data['val']['y_days'].numpy() - val_pred).mean())
    predictions = pd.DataFrame({'orig_case_id': data['test']['orig_case_id'],
                                'prefix_len': data['test']['prefix_len'].numpy(),
                                'y_true_days': data['test']['y_days'].numpy(),
                                'y_pred_days': predict_days(model, test_loader, device, *scale)})
    results = write_run_results(results_dir, info, predictions, val_mae,
                                best_epoch=best_epoch, stopped_epoch=stopped_epoch)
    print(f"PT {log_name} {train_set} run{run_id}: test MAE {results['test_MAE_days']:.3f} days "
          f"(val {results['val_MAE_days']:.3f}, best epoch {best_epoch})")
    return results
