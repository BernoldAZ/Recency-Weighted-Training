"""The result contract shared by every TRAIN_EVAL_*.py.

Each run directory results_per_log/<log>/<MODEL>_<train_set>_run<N>/ holds:

- train_set_info.json   chunk, case range and counts (from
                        chunking.select_train_rows) plus log, model, run_id;
- test_predictions.csv  orig_case_id, prefix_len, y_true_days, y_pred_days;
- test_results.json     test_MAE_days, val_MAE_days, best_epoch,
                        stopped_epoch.

test_results.json is written last: run_all_chunks.py skips a job when it
exists, and results_collector.py reads it together with train_set_info.json.
"""
import json
import os

import numpy as np

PREDICTION_COLUMNS = ['orig_case_id', 'prefix_len', 'y_true_days', 'y_pred_days']


def write_run_results(results_dir, train_set_info, test_predictions, val_MAE_days,
                      best_epoch=None, stopped_epoch=None):
    """Write the three contract files of one run.

    Parameters
    ----------
    results_dir : str
        The run directory (created if missing).
    train_set_info : dict
        Training set description; must include log, model and run_id.
    test_predictions : pd.DataFrame
        One row per test prefix, with columns `PREDICTION_COLUMNS`.
    val_MAE_days : float
        Validation MAE in days (of the best checkpoint).
    best_epoch, stopped_epoch : int or None
        None for models without training epochs (DUMMY).

    Returns
    -------
    results : dict
        The content of test_results.json. test_MAE_days is the mean
        |y_true_days - y_pred_days| over `test_predictions`.
    """
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, 'train_set_info.json'), 'w') as f:
        json.dump(train_set_info, f, indent=2)
    test_predictions[PREDICTION_COLUMNS].to_csv(
        os.path.join(results_dir, 'test_predictions.csv'), index=False)

    abs_err = np.abs(test_predictions['y_true_days'] - test_predictions['y_pred_days'])
    results = {
        'test_MAE_days': float(abs_err.mean()),
        'val_MAE_days': float(val_MAE_days),
        'best_epoch': best_epoch,
        'stopped_epoch': stopped_epoch,
    }
    with open(os.path.join(results_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    return results
