"""GGNN hyperparameter search, once per log on the full training set and the
validation set (SPEC Design Choice D).

Ported from baselines/GGNN/GGNN.py: `GGNN_model`, `net_train`,
`model_evaluate` and the Ax search of `main()` (`train_evaluate`, the search
space, `random_seed=123`, patience 10, the best arm = the trial with the
lowest observed validation MAE). The width options follow
`rt_encoding.ggnn_graphs.width_options` instead of the original's BPIC15 name
check. Changed for compute (SPEC Design Choice D): 30 trials instead of 100,
and at most 50 epochs per trial instead of 100.

Writes results_per_log/<log>/ggnn/best_params.json, which every GGNN run of
the log (full and all chunks, all seeds) reads.

Usage (from RemainingTime-Prediction/):
    python -c "from ggnn_search import search; search('Sepsis')"
"""
import copy
import json
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from ax.service.managed_loop import optimize
from torch.utils.data import DataLoader
from torch_geometric.nn import GatedGraphConv, global_mean_pool

from TRAIN_EVAL_GGNN import PrefixGraphs, my_collate, set_random_seed
from rt_encoding.ggnn_graphs import width_options

N_TRIALS = 30
TRIAL_EPOCHS = 50
TRIAL_PATIENCE = 10
AX_SEED = 123
SEARCH_SEED = 42             # the original runs its search under seed 42


# copied from baselines/GGNN/GGNN.py
class GGNN_model(nn.Module):
    def __init__(self, parameterization):
        super(GGNN_model, self).__init__()
        self.ggnn_dim = parameterization.get("neurons", 15)
        self.num_layers = parameterization.get("layers", 1)
        self.droppout_prob = parameterization.get("dropout", 0.2)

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


# ported from baselines/GGNN/GGNN.py (`num_epochs` is a parameter here, for
# the smoke tests; `torch.cat(labels)` replaces `torch.tensor(labels)`)
def net_train(net, train_loader, valid_loader, parameters, dtype, device,
              early_stop_patience, num_epochs=TRIAL_EPOCHS):
    net.to(dtype=dtype, device=device)
    min_delta = 0
    # Define loss and optimizer
    criterion = nn.L1Loss()
    # 0.001 is used if no lr is specified
    optimizer = optim.Adam(net.parameters(), lr=parameters.get("lr", 0.001))

    # Train Network
    not_improved_count = 0
    start_time = time.time()
    for epoch in range(num_epochs):
        net.train()
        training_loss = 0
        num_train = 0
        for inputs, labels in train_loader:
            # move data to proper dtype and device
            inputs = [[sub_item.to(device=device) for sub_item in item]
                      for item in inputs]
            labels = torch.cat(labels).to(device=device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward
            output = net(inputs)
            loss = criterion(output.reshape((1,-1)),labels.reshape((1,-1)))
            # back prop
            loss.backward()
            # optimize
            optimizer.step()
            training_loss+= loss.item()
            num_train+=1
        with torch.no_grad():
            net.eval()
            num_valid = 0
            validation_loss = 0
            for i,(inputs,targets) in enumerate(valid_loader):
                inputs = [[sub_item.to(device=device) for sub_item in item]
                          for item in inputs]
                targets = torch.cat(targets).to(device=device)
                yhat_valid = net(inputs)
                loss_valid = criterion(yhat_valid.reshape(
                    (1,-1)),targets.reshape((1,-1)))
                validation_loss+= loss_valid.item()
                num_valid+= 1
        avg_training_loss = training_loss/num_train
        avg_validation_loss = validation_loss/num_valid
        print('Epoch: {}, Training MAE : {}, Validation loss : {}'.format(
            epoch,avg_training_loss,avg_validation_loss))
        if (epoch==0):
            best_loss = avg_validation_loss
            best_model = copy.deepcopy(net)
        else:
            if (best_loss - avg_validation_loss >= min_delta):
                best_model = copy.deepcopy(net)
                best_loss = avg_validation_loss
                not_improved_count = 0
            else:
                not_improved_count += 1
        # Early stopping
        if not_improved_count == early_stop_patience:
            print('Validation performance didn\'t improve for {} epochs. '
                            'Training stops.'.format(early_stop_patience))
            break
    training_time = time.time() - start_time
    print('Training time:', training_time)
    return best_model


# ported from baselines/GGNN/GGNN.py (`torch.cat(targets)` as above)
def model_evaluate(net, data_loader, dtype, device):
    criterion = nn.L1Loss()
    net.eval()
    loss = 0
    total = 0
    with torch.no_grad():
        for i,(inputs,targets) in enumerate(data_loader):
            # move data to proper dtype and device
            inputs = [[sub_item.to(dtype=dtype, device=device)
                       for sub_item in item] for item in inputs]
            targets = torch.cat(targets).to(device=device)
            outputs = net(inputs)
            loss += criterion(outputs,targets)
            total += 1
    return loss.item() / total


def search(log_name, n_trials=N_TRIALS, num_epochs=None):
    """Run the Ax search for one log and write ggnn/best_params.json.

    Parameters
    ----------
    log_name : str
        Directory name under results_per_log/ (relative to the working
        directory).
    n_trials : int
        Number of Ax trials (original: 100).
    num_epochs : int or None
        Cap on the epochs per trial (default TRIAL_EPOCHS); for smoke tests.

    Returns
    -------
    dict
        The content of best_params.json.
    """
    dtype = torch.float
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_random_seed(SEARCH_SEED)
    ggnn_dir = os.path.join('results_per_log', log_name, 'ggnn')
    with open(os.path.join(ggnn_dir, 'meta.json')) as f:
        enc = json.load(f)
    data = torch.load(os.path.join(ggnn_dir, 'data.pt'))
    train_dataset = PrefixGraphs(data, 'train')
    val_dataset = PrefixGraphs(data, 'val')
    valid_loader = DataLoader(val_dataset, batch_size=len(val_dataset),
                              shuffle=False, collate_fn=my_collate)
    neurons = width_options(enc['n_features'], enc['n_activities'])

    def train_evaluate(parameterization):
        # constructing a new training data loader allows us to tune the batch size
        train_loader = DataLoader(train_dataset,
                                  batch_size=parameterization.get('batchsize', 32),
                                  shuffle=True, collate_fn=my_collate)
        # Get neural net
        untrained_net = GGNN_model(parameterization)
        # train
        trained_net = net_train(net=untrained_net,
                                train_loader=train_loader,
                                valid_loader = valid_loader,
                                parameters=parameterization, dtype=dtype,
                                device=device, early_stop_patience = TRIAL_PATIENCE,
                                num_epochs=num_epochs or TRIAL_EPOCHS)

        # return the accuracy of the model as it was trained in this run
        return model_evaluate(
            net=trained_net,
            data_loader=valid_loader,
            dtype=dtype,
            device=device,)

    best_parameters, values, experiment, model = optimize(
        parameters=[
            {'name': 'neurons', 'type': 'choice',
             'values': neurons, 'value_type': 'int'},
            {'name': 'layers', 'type': 'choice', 'values': [3, 4, 5],
             'value_type': 'int'},
            {'name': 'lr', 'type': 'range', 'bounds': [1e-4, 0.01],
             'value_type': 'float', 'log_scale': True},
            {'name': 'dropout', 'type': 'range', 'bounds': [0, 0.5],
             'value_type': 'float'},
            {'name': 'batchsize', 'type': 'choice',
             'values': [16, 32, 64], 'value_type': 'int'}],
        evaluation_function=train_evaluate, objective_name='MAE loss',
        minimize = True, random_seed = AX_SEED, total_trials = n_trials)
    df = experiment.fetch_data().df
    best_arm_name = df.arm_name[df['mean'] == df['mean'].min()].values[0]
    best_arm = experiment.arms_by_name[best_arm_name]
    print('Best arm is:', best_arm)

    result = {
        'params': {k: (int(v) if k in ('neurons', 'layers', 'batchsize') else float(v))
                   for k, v in best_arm.parameters.items()},
        'n_trials': n_trials,
        'trial_epochs': num_epochs or TRIAL_EPOCHS,
        'best_val_MAE_days': float(df['mean'].min()) * enc['divisor_rt'] / 86400,
        'width_options': neurons,
    }
    with open(os.path.join(ggnn_dir, 'best_params.json'), 'w') as f:
        json.dump(result, f, indent=2)
    return result
