#!/usr/bin/env python
"""Train and evaluate the suffix models on the full training set and on k
chronological, equal-size (in cases) chunks of it, for every event log.

Grid: run_id x event log x model x train set, where train set is 'full' or
'chunk<i>of<k>' (1 = oldest cases). The validation and test sets are the same
for every train set, so the test scores of the chunks can be compared
directly (RQ1: does older training data give worse performance on recent
data?).

Each job runs in a fresh subprocess so the GPU is fully released between
jobs; a job that runs out of GPU memory is retried on CPU. Results of run N
are stored in results_per_log/<log>/<MODEL>_<train_set>_run<N>/. A job is
skipped when its TEST_SET_RESULTS/averaged_results.pkl already exists, so it
is safe to re-run after an interruption. Logs without tensors are first
built from Logs/<log>.(xes.gz|xes|csv) with create_general_data.py.

Usage (from Suffix-Prediction/):
    python run_all_chunks.py                                  # run 1, 1 worker
    python run_all_chunks.py --run-ids 1 2 3 4 5 --workers 4  # 5 seeds, shared pool
    python run_all_chunks.py --n-chunks 3                     # full + 3 chunks
    python run_all_chunks.py --train-sets full chunk5of5      # only these train sets
    python run_all_chunks.py --no-train                       # re-evaluate saved models

With docker (PowerShell, from Suffix-Prediction/):
    docker run -d --rm -v "${PWD}:/app" --gpus all ppm-recency python3 run_all_chunks.py --run-ids 1 --workers 11 --n-chunks 5

Arguments
---------
   --run-id N            repetition index, also the seed (default 1)
   --run-ids N [N ...]   several repetitions on one shared worker pool
   --workers N           jobs trained in parallel (default 1)
   --n-chunks K          number of chronological chunks (default N_CHUNKS)
   --train-sets S [S ..] explicit train sets (default: full + every chunk)
   --progress-file PATH  override the progress log path
   --no-train            skip training, evaluate the saved best checkpoint
   --force               re-evaluate even if the result exists (implies --no-train)
   --num-epochs N        cap the number of epochs (default: model default)
   --root PATH           folder holding Logs/ and results_per_log/ (default: here)
"""

import argparse
import concurrent.futures
import os
import subprocess
import sys
import threading
import traceback
from datetime import datetime

# ---------------------------------------------------------------------------
# Models, logs and chunks
# ---------------------------------------------------------------------------

MODELS = [
    "SuTraN_NDA",
    # Ported in later tasks:
    # "SuTraN_DA",
    # "CRTP_LSTM_DA",
    # "CRTP_LSTM_NDA",
    # "ED_LSTM",
    # "SEP_LSTM",
]

EVENT_LOGS = [
    "BPIC15_1",
    "BPIC15_2",
    "BPIC15_3",
    "BPIC15_4",
    "BPIC15_5",
    "Sepsis",
    "DomesticDeclarations",
    "InternationalDeclarations",
    "PermitLog",
    "PrepaidTravelCost",
    "RequestForPayment",
]

N_CHUNKS = 5

# Models that need the tss_index parameter (non-data-aware variants).
_NDA_MODELS = {"SuTraN_NDA", "CRTP_LSTM_NDA", "ED_LSTM", "SEP_LSTM"}

# Model name -> prefix of its result directories.
_RESULT_PREFIX = {
    "SuTraN_DA":     "SUTRAN_DA",
    "SuTraN_NDA":    "SUTRAN_NDA",
    "CRTP_LSTM_DA":  "CRTP_LSTM_DA",
    "CRTP_LSTM_NDA": "CRTP_LSTM_NDA",
    "ED_LSTM":       "ED_LSTM",
    "SEP_LSTM":      "SEP_LSTM",
}

# Model name -> TRAIN_EVAL_*.py module.
_MODULE_MAP = {
    "SuTraN_DA":     "TRAIN_EVAL_SUTRAN_DA",
    "SuTraN_NDA":    "TRAIN_EVAL_SUTRAN_NDA",
    "CRTP_LSTM_DA":  "TRAIN_EVAL_CRTP_LSTM_DA",
    "CRTP_LSTM_NDA": "TRAIN_EVAL_CRTP_LSTM_ND",
    "ED_LSTM":       "TRAIN_EVAL_ED_LSTM",
    "SEP_LSTM":      "TRAIN_EVAL_SEP_LSTM",
}

_HERE = os.path.dirname(os.path.abspath(__file__))


def train_set_names(n_chunks):
    """['full', 'chunk1of<k>', ..., 'chunk<k>of<k>']"""
    return ['full'] + [f'chunk{i}of{n_chunks}' for i in range(1, n_chunks + 1)]


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def _log_dir(root, log_name):
    return os.path.join(root, 'results_per_log', log_name)


def run_dir(root, model, log_name, train_set, run_id):
    return os.path.join(_log_dir(root, log_name), f"{_RESULT_PREFIX[model]}_{train_set}_run{run_id}")


def result_exists(root, model, log_name, train_set, run_id):
    return os.path.isfile(os.path.join(run_dir(root, model, log_name, train_set, run_id),
                                       'TEST_SET_RESULTS', 'averaged_results.pkl'))


def data_exists(root, log_name):
    return os.path.isfile(os.path.join(_log_dir(root, log_name), 'train_tensordataset.pt'))


def _read_tss_index(root, log_name):
    path = os.path.join(_log_dir(root, log_name), 'tss_index.txt')
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return int(f.read().strip())


def _find_log_file(root, log_name):
    """Path to Logs/<log_name>.(xes.gz|xes|csv), or None."""
    for ext in ('.xes.gz', '.xes', '.csv'):
        path = os.path.join(root, 'Logs', f'{log_name}{ext}')
        if os.path.isfile(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Progress logging
# ---------------------------------------------------------------------------

_log_lock = threading.Lock()


def log_progress(progress_file, status, model, log_name, train_set, run_id, detail=None):
    header = (f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {status} | run={run_id} | model={model} "
              f"| log={log_name} | train_set={train_set}")
    with _log_lock:
        print(header, flush=True)
        with open(progress_file, 'a', encoding='utf-8') as f:
            f.write(header + '\n')
            if detail:
                for line in detail.splitlines():
                    f.write(f'    {line}\n')
        if detail:
            print(detail, flush=True)


# ---------------------------------------------------------------------------
# Subprocesses (one per job)
# ---------------------------------------------------------------------------

_OOM_EXIT_CODE = 42


class _OOMError(Exception):
    pass


def _preamble(root):
    return (f"import sys, os\n"
            f"sys.path.insert(0, {_HERE!r})\n"
            f"os.chdir({root!r})\n")


def _build_model_code(root, model, log_name, train_set, run_id, tss_index,
                      do_train, num_epochs, use_cpu):
    args = (f"log_name={log_name!r}, run_id={run_id}, train_set={train_set!r}, "
            f"results_dir={run_dir(root, model, log_name, train_set, run_id)!r}")
    if model in _NDA_MODELS:
        args += f", tss_index={tss_index}"
    if not do_train:
        args += ", do_train=False"
    if num_epochs is not None:
        args += f", num_epochs={num_epochs}"

    cpu_env = "os.environ['CUDA_VISIBLE_DEVICES'] = ''\n" if use_cpu else ""
    # On GPU, an out-of-memory error exits with a sentinel code so the job is
    # retried on CPU instead of counted as a failure.
    oom_guard = (
        "except Exception as _e:\n"
        "    _oom = 'out of memory' in str(_e).lower()\n"
        "    try:\n"
        "        import torch; _oom = _oom or isinstance(_e, torch.cuda.OutOfMemoryError)\n"
        "    except Exception: pass\n"
        "    if _oom:\n"
        f"        sys.exit({_OOM_EXIT_CODE})\n"
        "    raise\n"
    ) if not use_cpu else "except Exception: raise\n"

    return (_preamble(root) + cpu_env
            + f"import {_MODULE_MAP[model]} as m\n"
            + "try:\n"
            + f"    m.train_eval({args})\n"
            + oom_guard)


def _run_subprocess(code, cwd):
    result = subprocess.run([sys.executable, '-c', code], cwd=cwd)
    if result.returncode == _OOM_EXIT_CODE:
        raise _OOMError()
    if result.returncode != 0:
        raise RuntimeError(f"Subprocess exited with code {result.returncode}")


def _run_job(root, model, log_name, train_set, run_id, progress_file,
             do_train, force, num_epochs):
    """One (run_id, log, model, train_set) job. Called from the thread pool."""
    if not data_exists(root, log_name):
        print(f"[SKIP-NO-DATA] model={model} | log={log_name}", flush=True)
        return
    if not force and result_exists(root, model, log_name, train_set, run_id):
        print(f"[SKIP] run={run_id} | model={model} | log={log_name} | train_set={train_set}", flush=True)
        return
    if force:
        do_train = False
    tss = None
    if model in _NDA_MODELS:
        tss = _read_tss_index(root, log_name)
        if tss is None:
            print(f"[SKIP-NO-TSS] model={model} | log={log_name} — tss_index.txt missing, "
                  f"re-run preprocessing", flush=True)
            return

    log_progress(progress_file, "RUNNING", model, log_name, train_set, run_id)
    try:
        try:
            _run_subprocess(_build_model_code(root, model, log_name, train_set, run_id, tss,
                                              do_train, num_epochs, use_cpu=False), root)
        except _OOMError:
            log_progress(progress_file, "OOM→CPU", model, log_name, train_set, run_id)
            _run_subprocess(_build_model_code(root, model, log_name, train_set, run_id, tss,
                                              do_train, num_epochs, use_cpu=True), root)
        log_progress(progress_file, "DONE", model, log_name, train_set, run_id)
    except Exception:
        log_progress(progress_file, "ERROR", model, log_name, train_set, run_id,
                     detail=traceback.format_exc())


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def _run_preprocessing(root, event_logs):
    """Build tensors for every log that has none yet (sequential)."""
    for log_name in event_logs:
        if data_exists(root, log_name):
            continue
        log_file = _find_log_file(root, log_name)
        if log_file is None:
            print(f"[DATA-MISSING] {log_name} — not found in Logs/ (.xes.gz, .xes or .csv)", flush=True)
            continue
        print(f"[DATA-RUNNING] {log_name}", flush=True)
        code = (_preamble(root)
                + "from create_general_data import construct_datasets\n"
                + f"construct_datasets(log_path={log_file!r}, log_name={log_name!r}, root_dir={root!r})\n")
        try:
            _run_subprocess(code, root)
            print(f"[DATA-DONE] {log_name}", flush=True)
        except Exception:
            print(f"[DATA-ERROR] {log_name}\n{traceback.format_exc()}", flush=True)


def run_all(run_ids=(1,), models=None, event_logs=None, train_sets=None,
            n_chunks=N_CHUNKS, workers=1, root=_HERE, progress_file=None,
            do_train=True, force=False, num_epochs=None):
    """Run every (run_id, log, model, train_set) job on one shared thread
    pool, so exactly `workers` subprocesses stay busy across the whole set.

    Parameters
    ----------
    run_ids : iterable of int
        Repetitions; the run id is also the seed.
    models, event_logs : list of str or None
        Defaults: MODELS, EVENT_LOGS.
    train_sets : list of str or None
        Default: train_set_names(n_chunks), i.e. 'full' + every chunk.
    n_chunks : int
        Number of chronological chunks when `train_sets` is None.
    workers : int
        Number of jobs running in parallel.
    root : str
        Folder holding Logs/ and results_per_log/.
    progress_file : str or None
        Progress log. Default: <root>/run_all_chunks_progress_run<N>.log
        per run id.
    do_train, force : bool
        See the command line arguments.
    num_epochs : int or None
        Cap on training epochs; None keeps each model's default.
    """
    run_ids = list(run_ids)
    models = list(models or MODELS)
    event_logs = list(event_logs or EVENT_LOGS)
    train_sets = list(train_sets or train_set_names(n_chunks))
    root = os.path.abspath(root)
    os.makedirs(os.path.join(root, 'results_per_log'), exist_ok=True)

    print(f"Run IDs      : {run_ids}")
    print(f"Models       : {models}")
    print(f"Event logs   : {event_logs}")
    print(f"Train sets   : {train_sets}")
    print(f"Train / force: {do_train} / {force}")
    print(f"Workers      : {workers}")
    print(f"Total jobs   : {len(run_ids) * len(event_logs) * len(models) * len(train_sets)}\n", flush=True)

    # Step 1: preprocessing (once)
    _run_preprocessing(root, event_logs)

    # Step 2: one global pool over all jobs
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for run_id in run_ids:
            pf = progress_file or os.path.join(root, f'run_all_chunks_progress_run{run_id}.log')
            for log_name in event_logs:
                for model in models:
                    for train_set in train_sets:
                        fut = pool.submit(_run_job, root, model, log_name, train_set, run_id,
                                          pf, do_train, force, num_epochs)
                        futures[fut] = (run_id, model, log_name, train_set)
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
            except Exception:
                print(f"[JOB-FATAL] {futures[fut]}\n{traceback.format_exc()}", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Train the suffix models on the full training set and on "
                    "chronological chunks of it, for every event log.")
    parser.add_argument('--run-id', type=int, default=1,
                        help="Repetition to run; also the seed. (default: 1)")
    parser.add_argument('--run-ids', type=int, nargs='+', default=None,
                        help="Several repetitions on ONE shared worker pool. Overrides --run-id.")
    parser.add_argument('--workers', type=int, default=1,
                        help="Jobs trained in parallel. Increase only if GPU memory allows. (default: 1)")
    parser.add_argument('--n-chunks', type=int, default=N_CHUNKS,
                        help=f"Number of chronological chunks. (default: {N_CHUNKS})")
    parser.add_argument('--train-sets', nargs='+', default=None,
                        help="Explicit train sets, e.g. full chunk1of5. (default: full + every chunk)")
    parser.add_argument('--progress-file', default=None,
                        help="Override the progress log path.")
    parser.add_argument('--no-train', action='store_true',
                        help="Skip training; evaluate the saved best checkpoint.")
    parser.add_argument('--force', action='store_true',
                        help="Re-evaluate even if the result exists. Implies --no-train.")
    parser.add_argument('--num-epochs', type=int, default=None,
                        help="Cap the number of training epochs (default: model default).")
    parser.add_argument('--root', default=_HERE,
                        help="Folder holding Logs/ and results_per_log/. (default: this folder)")
    args = parser.parse_args()

    run_all(run_ids=args.run_ids or [args.run_id], train_sets=args.train_sets,
            n_chunks=args.n_chunks, workers=args.workers, root=args.root,
            progress_file=args.progress_file, do_train=not args.no_train,
            force=args.force, num_epochs=args.num_epochs)
