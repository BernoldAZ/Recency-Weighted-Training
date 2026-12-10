"""DUMMY baseline: predict the mean remaining time of the training prefixes
with the same prefix length (as in the PGTNet paper's DUMMY baseline).

Prefix lengths that do not occur in the training set fall back to the mean
over all its prefixes. The model has no training epochs and no checkpoint.

Called from RemainingTime-Prediction/ (run_all_chunks.py sets the working
directory), reading results_per_log/<log_name>/prefixes.parquet.
"""
import os

import numpy as np
import pandas as pd

from chunking import select_train_rows
from rt_results import write_run_results


def predict_by_length(train, target):
    """Per-prefix-length mean of `train['y_days']`, looked up for `target`.

    Parameters
    ----------
    train, target : pd.DataFrame
        Prefix tables with 'prefix_len' (and 'y_days' for `train`).

    Returns
    -------
    np.ndarray
        One prediction in days per row of `target`. Lengths unseen in
        `train` get the overall mean of `train['y_days']`.
    """
    means = train.groupby('prefix_len')['y_days'].mean()
    return target['prefix_len'].map(means).fillna(train['y_days'].mean()).to_numpy(dtype=float)


def train_eval(log_name, run_id=1, train_set="full", results_dir=None, do_train=True,
               num_epochs=None):
    """Fit DUMMY on `train_set` and write the result contract.

    Parameters
    ----------
    log_name : str
        Directory name under results_per_log/.
    run_id : int
        Repetition index (DUMMY is deterministic; only used for naming).
    train_set : str
        ``"full"`` or ``"chunk{i}of{k}"``.
    results_dir : str or None
        Default: results_per_log/<log_name>/DUMMY_<train_set>_run<run_id>/.
    do_train, num_epochs
        Ignored: DUMMY has no training loop or checkpoint. Kept for the
        shared signature.

    Returns
    -------
    dict
        The content of test_results.json.
    """
    log_dir = os.path.join('results_per_log', log_name)
    if results_dir is None:
        results_dir = os.path.join(log_dir, f'DUMMY_{train_set}_run{run_id}')

    prefixes = pd.read_parquet(os.path.join(log_dir, 'prefixes.parquet'))
    train = prefixes[prefixes['split'] == 'train'].reset_index(drop=True)
    val = prefixes[prefixes['split'] == 'val']
    test = prefixes[prefixes['split'] == 'test']

    rows, info = select_train_rows(log_dir, train_set, train['orig_case_id'])
    train = train.iloc[rows]
    info.update({'log': log_name, 'model': 'DUMMY', 'run_id': run_id})

    val_mae = np.abs(val['y_days'].to_numpy() - predict_by_length(train, val)).mean()
    predictions = pd.DataFrame({'orig_case_id': test['orig_case_id'].to_numpy(),
                                'prefix_len': test['prefix_len'].to_numpy(),
                                'y_true_days': test['y_days'].to_numpy(),
                                'y_pred_days': predict_by_length(train, test)})
    results = write_run_results(results_dir, info, predictions, val_mae)
    print(f"DUMMY {log_name} {train_set} run{run_id}: test MAE {results['test_MAE_days']:.3f} days "
          f"(val {results['val_MAE_days']:.3f})")
    return results
