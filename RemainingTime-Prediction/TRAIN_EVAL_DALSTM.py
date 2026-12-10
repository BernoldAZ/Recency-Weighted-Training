"""DALSTM (Navarin et al.) for remaining time prediction.

Ported from baselines/dalstm/DALSTM.py: `DALSTMModel`, `set_optimizer`,
`train_model` and the inference of `test_model` are kept as in the original,
with the paper settings of its `main()` (150 neurons, 2 LSTM layers, dropout
0.2, NAdam lr 1e-3 eps 1e-7, L1 loss, ReduceLROnPlateau(factor 0.5), batch
size = max prefix length, max 500 epochs, patience 20). Changes: the shared
`train_eval` signature, seed = run_id, the run directory, a training curve,
and the holdout data of rt_encoding/dalstm_tensors.py (no cross-validation).

Called from RemainingTime-Prediction/ (run_all_chunks.py sets the working
directory), reading results_per_log/<log_name>/dalstm/.
"""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import clip_grad_value_
from torch.utils.data import DataLoader, Dataset, Subset

from chunking import select_train_rows
from rt_results import write_run_results

# Hyperparameters of the original main()
N_NEURONS = 150
N_LAYERS = 2
DROPOUT = True
DROP_PROB = 0.2
MAX_EPOCHS = 500
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 0
CLIP_GRAD_NORM = False
CLIP_VALUE = 1.0
OPTIMIZER_TYPE = 'NAdam'
BASE_LR = 0.001
EPS = 1e-7
WEIGHT_DECAY = 0.0

CHECKPOINT = 'best_model.pt'


# copied from baselines/dalstm/DALSTM.py
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class PrefixWindows(Dataset):
    """Padded prefixes cut from the per-event feature matrix: the last
    `max_len` events of the prefix, zero-padded in front (Keras
    `pad_sequences` with padding='pre', truncating='pre')."""

    def __init__(self, X, split_data, max_len):
        self.X = X
        self.first = split_data['first']
        self.length = split_data['prefix_len']
        self.y = split_data['y_days']
        self.max_len = max_len

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        end = int(self.first[i] + self.length[i])
        k = min(int(self.length[i]), self.max_len)
        window = torch.zeros(self.max_len, self.X.shape[1])
        window[self.max_len - k:] = self.X[end - k:end]
        return window, self.y[i]


# copied from baselines/dalstm/DALSTM.py
class DALSTMModel(nn.Module):
    def __init__(self, input_size=None, hidden_size=None, n_layers=None,
                 max_len=None, dropout=True, p_fix=0.2):
        '''
        ARGUMENTS:
        input_size: number of features
        hidden_size: number of neurons in LSTM layers
        n_layers: number of LSTM layers
        max_len: maximum length for prefixes in the dataset
        dropout: apply dropout if "True", otherwise no dropout
        p_fix: dropout probability
        '''
        super(DALSTMModel, self).__init__()

        self.n_layers = n_layers
        self.dropout = dropout
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.dropout_layer = nn.Dropout(p=p_fix)
        self.batch_norm1 = nn.BatchNorm1d(max_len)
        self.linear1 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = x.float() # if tensors are saved in a different format
        x, (hidden_state,cell_state) = self.lstm1(x)
        if self.dropout:
            x = self.dropout_layer(x)
        x = self.batch_norm1(x)
        if self.n_layers > 1:
            for i in range(self.n_layers - 1):
                x, (hidden_state,cell_state) = self.lstm2(
                    x, (hidden_state,cell_state))
                if self.dropout:
                    x = self.dropout_layer(x)
                x = self.batch_norm1(x)
        yhat = self.linear1(x[:, -1, :]) # only the last one in the sequence
        return yhat.squeeze(dim=1)


# copied from baselines/dalstm/DALSTM.py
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


# ported from baselines/dalstm/DALSTM.py::train_model; returns the epoch of
# the best checkpoint, the last epoch run and the validation curve.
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
            inputs = batch[0].to(device)
            targets = batch[1].to(device)
            optimizer.zero_grad() # Resets the gradients
            outputs = model(inputs)
            loss = criterion(outputs, targets)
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
                inputs = batch[0].to(device)
                targets = batch[1].to(device)
                outputs = model(inputs)
                valid_loss = criterion(outputs, targets)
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


def predict(model, loader, device):
    """Predictions in days, in loader order (inference of `test_model`)."""
    model.eval()
    out = []
    with torch.no_grad():
        for inputs, _ in loader:
            out.append(model(inputs.to(device)).cpu())
    return torch.cat(out).numpy()


def train_eval(log_name, run_id=1, train_set="full", results_dir=None, do_train=True,
               num_epochs=None):
    """Train DALSTM on `train_set`, evaluate the best checkpoint and write the
    result contract (see rt_results.py).

    Parameters
    ----------
    log_name : str
        Directory name under results_per_log/.
    run_id : int
        Repetition index; also the random seed.
    train_set : str
        ``"full"`` or ``"chunk{i}of{k}"``.
    results_dir : str or None
        Default: results_per_log/<log_name>/DALSTM_<train_set>_run<run_id>/.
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
        results_dir = os.path.join(log_dir, f'DALSTM_{train_set}_run{run_id}')
    os.makedirs(results_dir, exist_ok=True)
    checkpoint_path = os.path.join(results_dir, CHECKPOINT)
    set_random_seed(run_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(os.path.join(log_dir, 'dalstm', 'meta.json')) as f:
        enc = json.load(f)
    data = torch.load(os.path.join(log_dir, 'dalstm', 'data.pt'))
    max_len, input_size = enc['max_len'], enc['input_size']

    rows, info = select_train_rows(log_dir, train_set, data['train_row_case_ids'])
    info.update({'log': log_name, 'model': 'DALSTM', 'run_id': run_id})
    train_dataset = Subset(PrefixWindows(data['X'], data['train'], max_len), rows.tolist())
    val_dataset = PrefixWindows(data['X'], data['val'], max_len)
    test_dataset = PrefixWindows(data['X'], data['test'], max_len)
    train_loader = DataLoader(train_dataset, batch_size=max_len, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=max_len, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=max_len, shuffle=False)

    model = DALSTMModel(input_size=input_size, hidden_size=N_NEURONS,
                        n_layers=N_LAYERS, max_len=max_len,
                        dropout=DROPOUT, p_fix=DROP_PROB).to(device)
    best_epoch = stopped_epoch = None
    if do_train:
        criterion = nn.L1Loss()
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

    val_pred = predict(model, val_loader, device)
    val_mae = float(np.abs(data['val']['y_days'].numpy() - val_pred).mean())
    predictions = pd.DataFrame({'orig_case_id': data['test']['orig_case_id'],
                                'prefix_len': data['test']['prefix_len'].numpy(),
                                'y_true_days': data['test']['y_days'].numpy(),
                                'y_pred_days': predict(model, test_loader, device)})
    results = write_run_results(results_dir, info, predictions, val_mae,
                                best_epoch=best_epoch, stopped_epoch=stopped_epoch)
    print(f"DALSTM {log_name} {train_set} run{run_id}: test MAE {results['test_MAE_days']:.3f} days "
          f"(val {results['val_MAE_days']:.3f}, best epoch {best_epoch})")
    return results
