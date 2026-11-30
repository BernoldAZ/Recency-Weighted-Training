"""Turn any event log (.xes, .xes.gz or .csv) into unbiased train / validation /
test tensors for the SuTraN-repo suffix models.

The split follows Weytjens & De Weerdt (strict temporal split, debiased test
start and end), as implemented in Preprocessing/. All outputs are written to
results_per_log/<log_name>/ next to this file.

Usage (all logs in a folder):
    from create_general_data import run_all_logs
    run_all_logs("Logs/", "split_summary.csv")
"""
import csv
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

# The SuTraN preprocessing code lives in Preprocessing/ next to this file, and
# all outputs are written to results_per_log/ next to this file.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from Preprocessing.from_log_to_tensors import log_to_tensors


def load_log(log_path):
    """Load an event log from a XES or CSV file.

    Parameters
    ----------
    log_path : str
        Path to the event log file. Must have a .xes, .xes.gz or .csv
        extension.

    Returns
    -------
    log : pandas.DataFrame
        Event log as a DataFrame. For XES files, columns follow the
        standard pm4py naming convention (e.g. 'case:concept:name',
        'concept:name', 'time:timestamp').
    """
    ext = os.path.splitext(log_path)[1].lower()
    if ext == '.xes' or ext == '.gz':
        from pm4py.objects.log.importer.xes import importer as xes_importer
        from pm4py.objects.conversion.log import converter
        event_log = xes_importer.apply(log_path)
        log = converter.apply(event_log, variant=converter.Variants.TO_DATA_FRAME)
    elif ext == '.csv':
        log = pd.read_csv(log_path)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Use '.xes', '.xes.gz' or '.csv'.")
    return log


def preprocess_log(log, timestamp_col='time:timestamp', timestamp_format=None,
                   bool_cols=None, str_cols=None):
    """Generic preprocessing for an event log DataFrame.

    Converts the timestamp column to a UTC datetime, and optionally coerces
    selected columns to string dtype (e.g. IDs or boolean flags that should
    be treated as categorical).

    Parameters
    ----------
    log : pandas.DataFrame
        Raw event log.
    timestamp_col : str, optional
        Name of the timestamp column. Default 'time:timestamp'.
    timestamp_format : str or None, optional
        strptime format string for the timestamp column. None lets pandas
        infer the format.
    bool_cols : list of str or None, optional
        Boolean columns to cast to str (categorical downstream).
    str_cols : list of str or None, optional
        Columns to cast to str (e.g. numeric IDs).

    Returns
    -------
    log : pandas.DataFrame
        Preprocessed event log.
    """
    if timestamp_format is not None:
        log[timestamp_col] = pd.to_datetime(log[timestamp_col], format=timestamp_format)
    else:
        log[timestamp_col] = pd.to_datetime(log[timestamp_col], utc=True)

    # Make timezone-aware if not already (assume UTC)
    if log[timestamp_col].dt.tz is None:
        log[timestamp_col] = log[timestamp_col].dt.tz_localize('UTC')
    else:
        log[timestamp_col] = log[timestamp_col].dt.tz_convert('UTC')

    for col in (str_cols or []):
        log[col] = log[col].astype('str')
    for col in (bool_cols or []):
        log[col] = log[col].astype('str')

    return log


def infer_feature_columns(log, case_id, act_label, timestamp, exclude_cols=None):
    """Automatically infer categorical and numeric feature columns.

    Convention (pm4py / XES standard): columns prefixed with 'case:' are
    case attributes, all other attribute columns are event attributes.
    Numeric dtype -> numeric feature, anything else -> categorical.

    Parameters
    ----------
    log : pandas.DataFrame
    case_id, act_label, timestamp : str
    exclude_cols : list of str or None
        Additional columns to exclude from feature detection.

    Returns
    -------
    cat_casefts, num_casefts, cat_eventfts, num_eventfts : list of str
    """
    mandatory = {case_id, act_label, timestamp}
    if exclude_cols:
        mandatory.update(exclude_cols)

    cat_casefts, num_casefts, cat_eventfts, num_eventfts = [], [], [], []
    for col in log.columns:
        if col in mandatory:
            continue
        is_case = col.startswith('case:')
        is_numeric = pd.api.types.is_numeric_dtype(log[col].dtype)
        if is_case:
            (num_casefts if is_numeric else cat_casefts).append(col)
        else:
            (num_eventfts if is_numeric else cat_eventfts).append(col)

    return cat_casefts, num_casefts, cat_eventfts, num_eventfts


def plot_split(log, log_name, case_id='case:concept:name', timestamp='time:timestamp',
               test_len_share=0.20, mode='preferred', start_date=None,
               start_before_date=None, end_date=None, max_days=None,
               debias_end=True, max_cases_shown=60, save_path=None):
    """Visualise the train/test split like the PreferredSplit /
    WorkaroundSplit reference figures. Each case is drawn as a horizontal
    bar from its first to its last event:

    - Blue : case ends before separation time -> training case
    - Grey : case starts at/after separation time -> test case
    - mode='preferred': Red = overlap part before separation time
      (discarded), Green = overlap part after (goes to test)
    - mode='workaround': Green = overlap part before (goes to training),
      Red = overlap part after (discarded)

    The same filters as the preprocessing pipeline are applied first
    (dates, `max_days`, end of dataset debiasing), so the separation time is
    the one used for the tensors. With `debias_end`, the `latest_start`
    moment is drawn as a dotted line: test prefixes ending after it are
    discarded.

    Parameters
    ----------
    log : pd.DataFrame
        Preprocessed event log (timestamp column is datetime).
    log_name : str
        Used for the plot title and default file name.
    max_cases_shown : int
        Max number of cases drawn (uniformly sampled from the
        chronologically sorted cases).
    save_path : str or None
        Output PNG path. Defaults to
        ``results_per_log/<log_name>/<log_name>_<mode>_split.png``.
    Other parameters as in `construct_datasets`.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.dates as mdates
    from Preprocessing.create_benchmarks import (
        start_from_date, end_before_date, start_before_date_select, limited_duration)

    # 1. Same pre-filtering as remainTimeOrClassifBenchmark
    df = log.copy()
    df[timestamp] = pd.to_datetime(df[timestamp], utc=True)
    if start_date:
        df = start_from_date(df, start_date, case_id, timestamp)
    if end_date:
        df = end_before_date(df, end_date, case_id, timestamp)
    if start_before_date:
        df = start_before_date_select(df, start_before_date, case_id, timestamp)
    df.drop_duplicates(inplace=True, ignore_index=True)
    df, latest_start = limited_duration(df, max_days, case_id, timestamp, debias_end=debias_end)

    # 2. Separation time (mirrors trainTestSplit)
    case_starts = df.groupby(case_id)[timestamp].min().sort_values()
    case_ends = df.groupby(case_id)[timestamp].max()
    sep_time = case_starts.iloc[int(len(case_starts) * (1 - test_len_share))]

    # 3. Sample cases uniformly across the chronologically sorted list
    all_cases = list(case_starts.index)
    if len(all_cases) > max_cases_shown:
        step = len(all_cases) / max_cases_shown
        sampled = [all_cases[int(i * step)] for i in range(max_cases_shown)]
    else:
        sampled = all_cases

    def to_num(ts):
        return mdates.date2num(pd.Timestamp(ts).tz_convert('UTC').tz_localize(None).to_datetime64())

    BLUE, GREY, RED, GREEN = '#5BC0DE', '#808080', '#D9534F', '#5CB85C'
    if mode == 'preferred':
        before_color, after_color = RED, GREEN
        before_label, after_label = 'Overlap → discarded from train', 'Overlap → goes to test'
    else:
        before_color, after_color = GREEN, RED
        before_label, after_label = 'Overlap → goes to train', 'Overlap → discarded from test'

    # 4. Draw
    fig, ax = plt.subplots(figsize=(12, 6))
    sep_num = to_num(sep_time)
    for y, cid in enumerate(sampled):
        s_num, e_num = to_num(case_starts[cid]), to_num(case_ends[cid])
        if case_ends[cid] < sep_time:
            ax.barh(y, e_num - s_num, left=s_num, height=0.7, color=BLUE, linewidth=0)
        elif case_starts[cid] >= sep_time:
            ax.barh(y, e_num - s_num, left=s_num, height=0.7, color=GREY, linewidth=0)
        else:
            ax.barh(y, sep_num - s_num, left=s_num, height=0.7, color=before_color, linewidth=0)
            ax.barh(y, e_num - sep_num, left=sep_num, height=0.7, color=after_color, linewidth=0)

    ax.axvline(sep_num, color='black', linestyle='--', linewidth=1.5)
    handles = [
        mpatches.Patch(color=BLUE, label='Train'),
        mpatches.Patch(color=GREY, label='Test'),
        mpatches.Patch(color=before_color, label=before_label),
        mpatches.Patch(color=after_color, label=after_label),
        plt.Line2D([0], [0], color='black', linestyle='--', label='Separation time'),
    ]
    if latest_start is not None:
        ax.axvline(to_num(latest_start), color='black', linestyle=':', linewidth=1.5)
        handles.append(plt.Line2D([0], [0], color='black', linestyle=':',
                                  label='Latest start (later test prefixes discarded)'))

    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.xticks(rotation=30, ha='right', fontsize=9)
    ax.set_yticks([])
    ax.set_ylabel('Cases', fontsize=12)
    ax.set_xlabel('Time', fontsize=12)
    mode_title = 'Preferred' if mode == 'preferred' else 'Workaround'
    ax.set_title(f'{mode_title} Train-Test Split — {log_name}', fontsize=14, fontweight='bold')
    ax.legend(handles=handles, loc='upper left', fontsize=9)
    plt.tight_layout()

    if save_path is None:
        out_dir = os.path.join('results_per_log', log_name)
        os.makedirs(out_dir, exist_ok=True)
        save_path = os.path.join(out_dir, f'{log_name}_{mode}_split.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Split plot saved to '{save_path}'")


def construct_datasets(log_path, log_name, root_dir=_HERE, **kwargs):
    """Run `_construct_datasets` from `root_dir` (by default the directory of
    this file), so every output lands in <root_dir>/results_per_log/,
    whatever the caller's working directory. See `_construct_datasets` for
    the other parameters.
    """
    log_path = os.path.abspath(log_path)
    cwd = os.getcwd()
    os.makedirs(root_dir, exist_ok=True)
    os.chdir(root_dir)
    try:
        return _construct_datasets(log_path, log_name, **kwargs)
    finally:
        os.chdir(cwd)


def _construct_datasets(
    log_path,
    log_name,
    # Mandatory column names
    case_id='case:concept:name',
    act_label='concept:name',
    timestamp='time:timestamp',
    # Preprocessing options
    timestamp_format=None,
    bool_cols=None,
    str_cols=None,
    # Feature specification (None = auto-detect)
    cat_casefts=None,
    num_casefts=None,
    cat_eventfts=None,
    num_eventfts=None,
    outcome=None,
    # Splitting / filtering parameters
    start_date=None,
    start_before_date=None,
    end_date=None,
    max_days=None,
    debias_end=True,
    test_len_share=0.20,
    val_len_share=0.20,
    window_size=None,
    mode='preferred',
    plot=True,
):
    """Load, preprocess, and convert an event log into train/val/test tensors.

    Outputs (in results_per_log/<log_name>/, relative to the working
    directory): train/val/test_tensordataset.pt, the SuTraN dict pickles,
    tss_index.txt, train_case_index.csv and (if `plot`) the split plot.

    Parameters
    ----------
    log_path : str
        Path to the event log (.xes, .xes.gz or .csv).
    log_name : str
        Identifier for the log; used as the output directory name and in
        file names.
    case_id, act_label, timestamp : str
        Column names. Defaults follow the XES standard.
    timestamp_format : str or None
        strptime format for timestamp parsing. None = auto-detect.
    bool_cols, str_cols : list of str or None
        Columns to cast to str before feature detection.
    cat_casefts, num_casefts, cat_eventfts, num_eventfts : list of str or None
        Feature columns. None = auto-detect from column prefixes and dtypes.
    outcome : str or None
        Name of a binary outcome column, or None.
    start_date, start_before_date, end_date : str or None
        "YYYY-MM" chronological outlier filters (see Preprocessing).
    max_days : float or None
        Maximum case duration in days; longer cases are discarded. If None,
        the 95th percentile of the case durations is used (the longest 5%
        of cases are removed, as in Weytjens & De Weerdt).
    debias_end : bool
        Apply Weytjens' end of dataset debiasing (default True).
    test_len_share : float
        Fraction of cases in the test set (chronological split).
    val_len_share : float
        Fraction of the remaining training cases in the validation set.
    window_size : int or None
        Maximum number of events per case; longer cases are discarded. If
        None, the 98.5th percentile of the case lengths is used.
    mode : {'preferred', 'workaround'}
        Train-test split mode; see `log_to_tensors`.
    plot : bool
        Save a split visualisation (default True).

    Returns
    -------
    counts : dict
        n_train/n_val/n_test (cases), train_pairs/val_pairs/test_pairs
        (prefix-suffix pairs), max_days, window_size.
    """
    # 1. Load and preprocess
    log = load_log(log_path)
    log = preprocess_log(log, timestamp_col=timestamp, timestamp_format=timestamp_format,
                         bool_cols=bool_cols, str_cols=str_cols)

    # 2. Infer features if not provided
    if any(f is None for f in [cat_casefts, num_casefts, cat_eventfts, num_eventfts]):
        inferred = infer_feature_columns(log, case_id, act_label, timestamp,
                                         exclude_cols=[outcome] if outcome else None)
        cat_casefts = cat_casefts if cat_casefts is not None else inferred[0]
        num_casefts = num_casefts if num_casefts is not None else inferred[1]
        cat_eventfts = cat_eventfts if cat_eventfts is not None else inferred[2]
        num_eventfts = num_eventfts if num_eventfts is not None else inferred[3]
        print("Auto-detected features:")
        print(f"  cat_casefts  : {cat_casefts}")
        print(f"  num_casefts  : {num_casefts}")
        print(f"  cat_eventfts : {cat_eventfts}")
        print(f"  num_eventfts : {num_eventfts}")

    # 3. Default filters, derived from the case length / duration distributions
    if window_size is None:
        window_size = int(np.percentile(log.groupby(case_id).size(), 98.5))
        print(f"Auto-derived window_size (98.5th percentile of case length): {window_size}")
    if max_days is None:
        g = log.groupby(case_id)[timestamp]
        durations = (g.max() - g.min()).dt.total_seconds() / (24 * 3600)
        max_days = float(durations.quantile(0.95))
        print(f"Auto-derived max_days (95th percentile of case duration): {max_days:.2f}")

    # 4. Plot the split (with the same filters as the pipeline)
    if plot:
        plot_split(log, log_name=log_name, case_id=case_id, timestamp=timestamp,
                   test_len_share=test_len_share, mode=mode, start_date=start_date,
                   start_before_date=start_before_date, end_date=end_date,
                   max_days=max_days, debias_end=debias_end)

    # 5. Full preprocessing pipeline
    case_starts = log.groupby(case_id)[timestamp].min()
    train_data, val_data, test_data, counts, train_row_case_ids = log_to_tensors(
        log,
        log_name=log_name,
        start_date=start_date,
        start_before_date=start_before_date,
        end_date=end_date,
        max_days=max_days,
        test_len_share=test_len_share,
        val_len_share=val_len_share,
        window_size=window_size,
        mode=mode,
        case_id=case_id,
        act_label=act_label,
        timestamp=timestamp,
        cat_casefts=cat_casefts,
        num_casefts=num_casefts,
        cat_eventfts=cat_eventfts,
        num_eventfts=num_eventfts,
        outcome=outcome,
        debias_end=debias_end,
    )

    # 6. Save tensors and metadata
    output_directory = os.path.join('results_per_log', log_name)
    os.makedirs(output_directory, exist_ok=True)
    torch.save(train_data, os.path.join(output_directory, 'train_tensordataset.pt'))
    torch.save(val_data, os.path.join(output_directory, 'val_tensordataset.pt'))
    torch.save(test_data, os.path.join(output_directory, 'test_tensordataset.pt'))

    # tss_index: position of 'ts_start' among the prefix numericals
    # (num_casefts + num_eventfts + ['ts_start', 'ts_prev']); needed by the
    # non-data-aware (NDA) models.
    tss_index = len(num_casefts) + len(num_eventfts)
    with open(os.path.join(output_directory, 'tss_index.txt'), 'w') as f:
        f.write(str(tss_index))

    # One row per training tensor row: which case it comes from and when that
    # case started. Used to split the training set into chronological chunks.
    train_case_index = pd.DataFrame({
        'row': np.arange(len(train_row_case_ids)),
        'orig_case_id': train_row_case_ids,
        'case_start': case_starts.loc[train_row_case_ids].reset_index(drop=True),  # keeps UTC
    })
    train_case_index.to_csv(os.path.join(output_directory, 'train_case_index.csv'), index=False)

    print(f"Tensors saved to '{output_directory}/' (tss_index = {tss_index})")
    print(f"Cases – train: {counts['n_train']}  val: {counts['n_val']}  test: {counts['n_test']}")
    print(f"Pairs – train: {counts['train_pairs']}  val: {counts['val_pairs']}  test: {counts['test_pairs']}")

    counts['max_days'] = max_days
    counts['window_size'] = window_size
    return counts


# ─────────────────────────────────────────────
# Batch runner (all logs in a folder)
# ─────────────────────────────────────────────

_SUMMARY_FIELDS = ['log', 'n_train', 'train_pairs', 'n_val', 'val_pairs',
                   'n_test', 'test_pairs', 'max_days', 'window_size', 'error']


def _log_stem(fname):
    """File name without its log extension ('a.xes.gz' -> 'a')."""
    for ext in ('.xes.gz', '.xes', '.csv'):
        if fname.lower().endswith(ext):
            return fname[:-len(ext)]
    return None


def _run_one_log(args):
    """ProcessPoolExecutor worker: build one log, return its summary row."""
    log_path, log_name, kw = args
    try:
        counts = construct_datasets(log_path, log_name, **kw)
        return {'log': log_name, **counts, 'error': ''}
    except Exception as exc:
        return {'log': log_name, 'error': f'{type(exc).__name__}: {exc}'}


def run_all_logs(folder, output_file, n_workers=None, **kwargs):
    """Run `construct_datasets` for every event log in `folder`, in
    parallel, and write a summary CSV with one row per log.

    A log that fails gets a row with its error message; the other logs
    still run. Files that are not .xes, .xes.gz or .csv are ignored. The
    log name is the file name without extension.

    Parameters
    ----------
    folder : str
        Directory containing the event logs.
    output_file : str
        Path of the summary CSV (created or overwritten).
    n_workers : int or None
        Number of parallel worker processes. None = os.cpu_count().
    **kwargs
        Passed to `construct_datasets` for every log (e.g. `root_dir`,
        `plot`, `test_len_share`, `debias_end`).

    Notes
    -----
    Workers are started with 'spawn' instead of 'fork': forking a process
    that already used torch can deadlock (torch's thread pools do not survive
    a fork). As with any 'spawn' pool, a script calling this function needs
    an `if __name__ == '__main__':` guard; notebooks and `python -c` do not.
    """
    files = sorted(
        (os.path.join(folder, f), _log_stem(f))
        for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f)) and _log_stem(f)
    )
    if not files:
        print(f"No log files found in '{folder}'.")
        return

    workers = min(n_workers or os.cpu_count(), len(files))
    print(f"Processing {len(files)} logs with {workers} workers ...")
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_SUMMARY_FIELDS, restval='')
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=workers,
                                 mp_context=multiprocessing.get_context('spawn')) as executor:
            futures = [executor.submit(_run_one_log, (path, name, kwargs)) for path, name in files]
            for future in as_completed(futures):
                r = future.result()
                if r['error']:
                    print(f"  ERROR  {r['log']}: {r['error']}")
                else:
                    print(f"  {r['log']}  train={r['n_train']} ({r['train_pairs']} pairs)  "
                          f"val={r['n_val']} ({r['val_pairs']} pairs)  "
                          f"test={r['n_test']} ({r['test_pairs']} pairs)")
                writer.writerow(r)
                f.flush()

    print(f"\nSummary written to '{output_file}'.")


if __name__ == '__main__':
    # ------------------------------------------------------------------ #
    # Edit the variables below to match your event log.                   #
    # ------------------------------------------------------------------ #
    LOG_PATH = 'Logs/my_log.xes'   # or .xes.gz / .csv
    LOG_NAME = 'my_log'

    construct_datasets(
        log_path=LOG_PATH,
        log_name=LOG_NAME,
        # Standard XES column names — change if your CSV uses different names.
        case_id='case:concept:name',
        act_label='concept:name',
        timestamp='time:timestamp',
        # None = auto-detect from column prefixes / dtypes.
        cat_casefts=None, num_casefts=None, cat_eventfts=None, num_eventfts=None,
        outcome=None,
        # Filters: None = no date filter / auto max_days (p95) / auto window (p98.5).
        start_date=None, start_before_date=None, end_date=None,
        max_days=None, window_size=None, debias_end=True,
        test_len_share=0.20, val_len_share=0.20,
        mode='preferred',
        plot=True,
    )
