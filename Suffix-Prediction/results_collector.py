"""Collect the results of every finished run of run_all_chunks.py into one CSV.

A run is a directory results_per_log/<log>/<MODEL>_<train_set>_run<N>/ with
train_set_info.json and TEST_SET_RESULTS/averaged_results.pkl. Unfinished
runs (no averaged_results.pkl) are left out.

Usage (from Suffix-Prediction/):
    python results_collector.py                       # -> chunk_results.csv
    python results_collector.py --output my_results.csv
"""
import argparse
import glob
import json
import os
import pickle

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

COLUMNS = ['log', 'model', 'train_set', 'chunk', 'n_chunks', 'run_id',
           'first_case_start', 'last_case_start', 'n_cases', 'n_pairs',
           'best_epoch', 'test_DL_sim', 'test_MAE_RRT_min', 'test_MAE_TTNE_min']


def collect_results(root=_HERE, output_file='chunk_results.csv'):
    """Gather one row per finished run and write them to `output_file`.

    Parameters
    ----------
    root : str
        Folder holding results_per_log/.
    output_file : str
        CSV path; relative paths are relative to `root`.

    Returns
    -------
    pd.DataFrame
        One row per run, columns `COLUMNS`, sorted by log, model,
        train set and run id.
    """
    rows = []
    pattern = os.path.join(root, 'results_per_log', '*', '*_run*', 'train_set_info.json')
    for info_path in glob.glob(pattern):
        run_dir = os.path.dirname(info_path)
        results_path = os.path.join(run_dir, 'TEST_SET_RESULTS', 'averaged_results.pkl')
        if not os.path.isfile(results_path):
            continue
        with open(info_path) as f:
            info = json.load(f)
        with open(results_path, 'rb') as f:
            avg = pickle.load(f)
        rows.append({
            **{k: info[k] for k in ['log', 'model', 'train_set', 'chunk', 'n_chunks', 'run_id',
                                    'first_case_start', 'last_case_start', 'n_cases', 'n_pairs']},
            'best_epoch': avg.get('best_epoch'),
            'test_DL_sim': avg['DL sim'],
            'test_MAE_RRT_min': avg['MAE RRT minutes'],
            'test_MAE_TTNE_min': avg['MAE TTNE minutes'],
        })

    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.sort_values(['log', 'model', 'n_chunks', 'chunk', 'run_id'],
                        na_position='first', kind='mergesort').reset_index(drop=True)
    out = output_file if os.path.isabs(output_file) else os.path.join(root, output_file)
    df.to_csv(out, index=False)
    print(f"{len(df)} runs written to '{out}'.")
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Collect all finished runs into one CSV.")
    parser.add_argument('--output', default='chunk_results.csv',
                        help="Output CSV (relative to --root). (default: chunk_results.csv)")
    parser.add_argument('--root', default=_HERE,
                        help="Folder holding results_per_log/. (default: this folder)")
    args = parser.parse_args()
    collect_results(root=args.root, output_file=args.output)
