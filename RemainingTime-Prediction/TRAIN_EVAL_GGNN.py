"""GGNN (Duong et al.) for remaining time prediction.

Ported from baselines/GGNN/GGNN.py: `EventLogData` / `my_collate`,
`GGNN_model2`, `training_method` and `inference_method` are kept as in the
original (Adam, L1 loss, max 100 epochs, patience 20, the whole validation
set as one batch, test batch size 1). The hyperparameters (neurons, layers,
lr, dropout, batch size) come from results_per_log/<log>/ggnn/best_params.json,
written once per log by ggnn_search.py (SPEC Design Choice D). Changes: the
shared `train_eval` signature, seed = run_id, the run directory, the holdout
data of rt_encoding/ggnn_graphs.py (no cross-validation).
"""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torch_geometric.nn import GatedGraphConv, global_mean_pool

from chunking import select_train_rows
from rt_encoding.ggnn_graphs import width_options
from rt_results import write_run_results

MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 20
CHECKPOINT = 'best_model.pt'


def smoke_params(n_features, n_activities):
    """Used only when best_params.json is missing and `num_epochs` is
    overridden (smoke tests); never for real runs."""
    return {'neurons': width_options(n_features, n_activities)[0], 'layers': 3,
            'lr': 0.001, 'dropout': 0.2, 'batchsize': 32}


# copied from baselines/GGNN/GGNN.py
def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class PrefixGraphs(Dataset):
    """`EventLogData` over the stored per-event graph data: item i is
    [[X, A, V], y] for the chain graph of prefix i."""

    def __init__(self, data, split):
        self.X, self.edge_w = data['X'], data['edge_w']
        self.first = data[split]['first']
        self.length = data[split]['prefix_len']
        self.y = data[split]['y'].reshape((-1, 1))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        f, k = int(self.first[idx]), int(self.length[idx])
        A = torch.stack([torch.arange(k - 1), torch.arange(1, k)])
        return [[self.X[f:f + k], A, self.edge_w[f:f + k - 1]], self.y[idx]]


# copied from baselines/GGNN/GGNN.py
def my_collate(batch):
    data = [item[0] for item in batch]
    Y = [item[1] for item in batch]
    return [data, Y]


# copied from baselines/GGNN/GGNN.py
class GGNN_model2(nn.Module):
    def __init__(self, ggnn_dim, num_layers, droppout_prob):
        super(GGNN_model2, self).__init__()
        self.ggnn_dim = ggnn_dim
        self.num_layers = num_layers
        self.droppout_prob = droppout_prob

        self.ggnn = GatedGraphConv(self.ggnn_dim, num_layers=self.num_layers)
        self.fc = nn.Sequential(
            nn.Dropout(p = self.droppout_prob),
            nn.Linear(self.ggnn_dim,256),
            nn.ReLU(),
            nn.Linear(256,256),
            nn.ReLU(),
            nn.Dropout(p = self.droppout_prob),
            nn.Linear(256,1),
        )

    # Progresses data across layers
    def forward(self, x):
        x = [self.ggnn(X, A.to(torch.long), V) for i, (X, A, V ) in enumerate(x)]
        x = torch.stack([global_mean_pool(single_x, batch = None) for single_x in x])
        x = x.squeeze(1)
        out = self.fc(x)
        return out.squeeze(1)


# ported from baselines/GGNN/GGNN.py::training_method; returns the epoch of
# the best checkpoint, the last epoch run and the loss curve.
# (`torch.cat(targets)` replaces `torch.tensor(targets)` on the list of
# one-element tensors; same values.)
def training_method (train_loader=None, valid_loader=None, ggnn_dim=None,
                     num_layers=None, droppout_prob=None, lr_value=None,
                     device=None, checkpoint_path=None, num_epochs=MAX_EPOCHS):
    early_stop_patience = EARLY_STOP_PATIENCE
    min_delta = 0
    model = GGNN_model2(ggnn_dim, num_layers, droppout_prob)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(),lr=lr_value)
    model = model.to(device)
    curve = []
    not_improved_count = 0
    best_epoch = 1
    for epoch in range(num_epochs):
        model.train()
        training_loss = 0
        num_train = 0
        for i, (inputs,targets) in enumerate(train_loader):
            inputs = [[sub_item.to(device=device) for sub_item in item]
                      for item in inputs]
            targets = torch.cat(targets).to(device=device)

            optimizer.zero_grad() # Clearing the gradients
            yhat = model(inputs)
            loss = criterion(yhat.reshape((1,-1)),targets.reshape((1,-1)))
            loss.backward()
            optimizer.step()

            training_loss+= loss.item()
            num_train+=1
        with torch.no_grad():
            model.eval()
            num_valid = 0
            validation_loss = 0
            for i,(inputs,targets) in enumerate(valid_loader):
                inputs = [[sub_item.to(device=device) for sub_item in item]
                          for item in inputs]
                targets = torch.cat(targets).to(device=device)
                yhat_valid = model(inputs)
                loss_valid = criterion(
                    yhat_valid.reshape((1,-1)),targets.reshape((1,-1)))
                validation_loss+= loss_valid.item()
                num_valid+= 1
        avg_training_loss = training_loss/num_train
        avg_validation_loss = validation_loss/num_valid
        print(
            "Epoch: {}, Training MAE : {}, Validation loss : {}".format(
                epoch,avg_training_loss,avg_validation_loss))
        curve.append({'epoch': epoch + 1, 'train_loss': avg_training_loss,
                      'val_loss': avg_validation_loss})
        if (epoch==0):
            best_loss = avg_validation_loss
            torch.save(model.state_dict(), checkpoint_path)
        else:
            if (best_loss - avg_validation_loss >= min_delta):
                torch.save(model.state_dict(), checkpoint_path)
                best_loss = avg_validation_loss
                best_epoch = epoch + 1
                not_improved_count = 0
            else:
                not_improved_count += 1
        # Early stopping
        if not_improved_count == early_stop_patience:
            print('Validation performance didn\'t improve for {} epochs. '
                            'Training stops.'.format(early_stop_patience))
            break
    return best_epoch, epoch + 1, curve


def predict_days(model, loader, divisor_rt, device):
    """Predictions in days, in loader order (inference_method: yhat *
    divisor_rt / 86400)."""
    model.eval()
    out = []
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = [[sub_item.to(dtype=torch.float, device=device)
                       for sub_item in item] for item in inputs]
            out.append(model(inputs).cpu())
    return torch.cat(out).numpy() * divisor_rt / 86400


def load_params(log_dir, enc, num_epochs):
    """Hyperparameters from ggnn/best_params.json; test-only defaults when
    the file is missing and `num_epochs` is overridden."""
    path = os.path.join(log_dir, 'ggnn', 'best_params.json')
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)['params']
    if num_epochs is None:
        raise FileNotFoundError(f"{path} missing: run ggnn_search.search() for this log first")
    print(f"WARNING: {path} missing; using test-only defaults")
    return smoke_params(enc['n_features'], enc['n_activities'])


def train_eval(log_name, run_id=1, train_set="full", results_dir=None, do_train=True,
               num_epochs=None):
    """Train GGNN on `train_set`, evaluate the best checkpoint and write the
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
        Default: results_per_log/<log_name>/GGNN_<train_set>_run<run_id>/.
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
        results_dir = os.path.join(log_dir, f'GGNN_{train_set}_run{run_id}')
    os.makedirs(results_dir, exist_ok=True)
    checkpoint_path = os.path.join(results_dir, CHECKPOINT)
    set_random_seed(run_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(os.path.join(log_dir, 'ggnn', 'meta.json')) as f:
        enc = json.load(f)
    data = torch.load(os.path.join(log_dir, 'ggnn', 'data.pt'))
    params = load_params(log_dir, enc, num_epochs)

    rows, info = select_train_rows(log_dir, train_set, data['train_row_case_ids'])
    info.update({'log': log_name, 'model': 'GGNN', 'run_id': run_id, 'params': params})
    val_dataset = PrefixGraphs(data, 'val')
    train_loader = DataLoader(Subset(PrefixGraphs(data, 'train'), rows.tolist()),
                              batch_size=params['batchsize'], shuffle=True,
                              collate_fn=my_collate)
    valid_loader = DataLoader(val_dataset, batch_size=len(val_dataset),
                              shuffle=False, collate_fn=my_collate)
    test_loader = DataLoader(PrefixGraphs(data, 'test'), batch_size=1,
                             shuffle=False, collate_fn=my_collate)

    best_epoch = stopped_epoch = None
    if do_train:
        best_epoch, stopped_epoch, curve = training_method(
            train_loader=train_loader, valid_loader=valid_loader,
            ggnn_dim=params['neurons'], num_layers=params['layers'],
            droppout_prob=params['dropout'], lr_value=params['lr'],
            device=device, checkpoint_path=checkpoint_path,
            num_epochs=num_epochs or MAX_EPOCHS)
        pd.DataFrame(curve).to_csv(os.path.join(results_dir, 'training_curve.csv'), index=False)

    model = GGNN_model2(params['neurons'], params['layers'], params['dropout']).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    val_pred = predict_days(model, valid_loader, enc['divisor_rt'], device)
    val_mae = float(np.abs(data['val']['y_days'].numpy() - val_pred).mean())
    predictions = pd.DataFrame({'orig_case_id': data['test']['orig_case_id'],
                                'prefix_len': data['test']['prefix_len'].numpy(),
                                'y_true_days': data['test']['y_days'].numpy(),
                                'y_pred_days': predict_days(model, test_loader,
                                                            enc['divisor_rt'], device)})
    results = write_run_results(results_dir, info, predictions, val_mae,
                                best_epoch=best_epoch, stopped_epoch=stopped_epoch)
    print(f"GGNN {log_name} {train_set} run{run_id}: test MAE {results['test_MAE_days']:.3f} days "
          f"(val {results['val_MAE_days']:.3f}, best epoch {best_epoch})")
    return results
