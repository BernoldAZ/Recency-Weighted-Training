"""Turn any event log (.xes, .xes.gz or .csv) into an unbiased train /
validation / test split and the shared remaining-time prefix table.

The split follows Weytjens & De Weerdt (strict temporal split, debiased test
start and end), as implemented in Preprocessing/ (copied from the
Suffix-Prediction project; the two projects are independent). All outputs are
written to results_per_log/<log_name>/ next to this file:

- split_cases.csv       one row per retained case and its split
- split_meta.json       split time, latest_start, max_days, normalization
                        factor and feature columns
- events.pkl            the retained events with a 'split' column (input of
                        the model encoders)
- prefixes.parquet      the shared prefix table (rt_encoding/prefixes.py)
- dalstm/, pt/, ggnn/,  one encoding per model, fitted on the training set
  pgtnet/
                        (rt_encoding/; see `build_encodings`)
- <log>_preferred_split.png

Usage (all logs in a folder):
    from create_general_data import run_all_logs
    run_all_logs("Logs/", "split_summary.csv")
"""
import csv
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from Preprocessing.create_benchmarks import remainTimeOrClassifBenchmark, sort_log
from Preprocessing.splits import split_train_val
from rt_encoding.prefixes import build_prefix_table


# The functions load_log, preprocess_log, infer_feature_columns and plot_split
# are copied from Suffix-Prediction/create_general_data.py (2026-12-09).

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
    # Splitting / filtering parameters
    start_date=None,
    start_before_date=None,
    end_date=None,
    max_days=None,
    debias_end=True,
    test_len_share=0.20,
    val_len_share=0.20,
    plot=True,
    # Model encodings
    encodings=True,
    dalstm_attributes=None,
    pgtnet_attributes=None,
):
    """Load an event log, split it into unbiased train / val / test cases and
    build the shared prefix table.

    Parameters
    ----------
    log_path : str
        Path to the event log (.xes, .xes.gz or .csv).
    log_name : str
        Identifier for the log; used as the output directory name.
    case_id, act_label, timestamp : str
        Column names. Defaults follow the XES standard.
    timestamp_format : str or None
        strptime format for timestamp parsing. None = auto-detect.
    bool_cols, str_cols : list of str or None
        Columns to cast to str before feature detection.
    cat_casefts, num_casefts, cat_eventfts, num_eventfts : list of str or None
        Feature columns. None = auto-detect from column prefixes and dtypes.
    start_date, start_before_date, end_date : str or None
        "YYYY-MM" chronological outlier filters (see Preprocessing).
    max_days : float or None
        Maximum case duration in days; longer cases are discarded. If None,
        the 95th percentile of the case durations is used (the longest 5%
        of cases are removed, as in Weytjens & De Weerdt).
    debias_end : bool
        Apply Weytjens' end of dataset debiasing (default True).
    test_len_share : float
        Fraction of cases in the test set (chronological split, mode
        'preferred').
    val_len_share : float
        Fraction of the remaining training cases in the validation set (the
        latest-starting ones).
    plot : bool
        Save a split visualisation (default True).
    encodings : bool
        Also build the model encodings (default True); see `build_encodings`.
    dalstm_attributes : list of str or None
        DALSTM event attributes; None = the log's entry in
        baselines/dalstm/preprocessing_config.yaml.
    pgtnet_attributes : dict or None
        PGTNet attribute lists (keys as in rt_encoding/pgtnet_graphs.py
        ATTRIBUTE_KEYS, case attributes with their 'case:' prefix); None =
        the log's file in conversion_configs/.

    Returns
    -------
    counts : dict
        n_train/n_val/n_test (cases), train_prefixes/val_prefixes/
        test_prefixes, max_days, norm_factor_days.
    """
    # 1. Load and preprocess
    log = load_log(log_path)
    log = preprocess_log(log, timestamp_col=timestamp, timestamp_format=timestamp_format,
                         bool_cols=bool_cols, str_cols=str_cols)

    # 2. Infer features if not provided
    if any(f is None for f in [cat_casefts, num_casefts, cat_eventfts, num_eventfts]):
        inferred = infer_feature_columns(log, case_id, act_label, timestamp)
        cat_casefts = cat_casefts if cat_casefts is not None else inferred[0]
        num_casefts = num_casefts if num_casefts is not None else inferred[1]
        cat_eventfts = cat_eventfts if cat_eventfts is not None else inferred[2]
        num_eventfts = num_eventfts if num_eventfts is not None else inferred[3]
        print("Auto-detected features:")
        print(f"  cat_casefts  : {cat_casefts}")
        print(f"  num_casefts  : {num_casefts}")
        print(f"  cat_eventfts : {cat_eventfts}")
        print(f"  num_eventfts : {num_eventfts}")

    # 3. Default max_days from the case duration distribution
    if max_days is None:
        g = log.groupby(case_id)[timestamp]
        durations = (g.max() - g.min()).dt.total_seconds() / (24 * 3600)
        max_days = float(durations.quantile(0.95))
        print(f"Auto-derived max_days (95th percentile of case duration): {max_days:.2f}")

    # 4. Plot the split (with the same filters as the split itself)
    if plot:
        plot_split(log, log_name=log_name, case_id=case_id, timestamp=timestamp,
                   test_len_share=test_len_share, mode='preferred', start_date=start_date,
                   start_before_date=start_before_date, end_date=end_date,
                   max_days=max_days, debias_end=debias_end)

    # 5. Weytjens split: train+val / test cases, then train / val
    log = sort_log(log, case_id=case_id, timestamp=timestamp)
    train_df, test_df, first_prefix_dict, latest_start = remainTimeOrClassifBenchmark(
        log, log_name, start_date, start_before_date, end_date, max_days,
        test_len_share, case_id, timestamp, mode='preferred', output_type=None,
        debias_end=debias_end)
    train_df, val_df = split_train_val(train_df, val_len_share, case_id, timestamp)

    # Separation time, as in trainTestSplit: start of the first test case in
    # the chronologically sorted retained cases.
    # (Series sorting, not np.sort, so the timestamp keeps its UTC timezone.)
    all_starts = pd.concat([train_df, val_df, test_df]).groupby(case_id)[timestamp].min().sort_values()
    split_time = all_starts.iloc[int(len(all_starts) * (1 - test_len_share))]

    # 6. Retained events with their split, cases in chronological start order
    events = pd.concat([train_df.assign(split='train'), val_df.assign(split='val'),
                        test_df.assign(split='test')], ignore_index=True)
    events = sort_log(events, case_id=case_id, timestamp=timestamp)

    # 7. One row per case
    g = events.groupby(case_id, sort=False)
    first_split = g['split'].first()
    split_cases = pd.DataFrame({'orig_case_id': first_split.index,
                                'split': first_split.values})
    split_cases['case_start'] = g[timestamp].min().values
    split_cases['case_end'] = g[timestamp].max().values
    split_cases['n_events'] = g.size().values
    split_cases['first_test_event_idx'] = split_cases['orig_case_id'].map(first_prefix_dict).astype('Int64')

    train_cases = split_cases[split_cases['split'] == 'train']
    norm_factor_days = float((train_cases['case_end'] - train_cases['case_start'])
                             .dt.total_seconds().max() / 86400)

    # 8. Shared prefix table
    prefixes = build_prefix_table(events, case_id, timestamp,
                                  first_prefix_dict=first_prefix_dict,
                                  latest_start=latest_start)

    # 9. Save
    output_directory = os.path.join('results_per_log', log_name)
    os.makedirs(output_directory, exist_ok=True)
    split_cases.to_csv(os.path.join(output_directory, 'split_cases.csv'), index=False)
    events.to_pickle(os.path.join(output_directory, 'events.pkl'))
    prefixes.to_parquet(os.path.join(output_directory, 'prefixes.parquet'), index=False)
    meta = {
        'log_name': log_name,
        'case_id': case_id, 'act_label': act_label, 'timestamp': timestamp,
        'split_time': split_time.isoformat(),
        'latest_start': None if latest_start is None else pd.Timestamp(latest_start).isoformat(),
        'max_days': max_days,
        'norm_factor_days': norm_factor_days,
        'debias_end': debias_end,
        'test_len_share': test_len_share,
        'val_len_share': val_len_share,
        'cat_casefts': cat_casefts, 'num_casefts': num_casefts,
        'cat_eventfts': cat_eventfts, 'num_eventfts': num_eventfts,
    }
    with open(os.path.join(output_directory, 'split_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    counts = {'max_days': max_days, 'norm_factor_days': norm_factor_days}
    for split in ['train', 'val', 'test']:
        counts[f'n_{split}'] = int((split_cases['split'] == split).sum())
        counts[f'{split}_prefixes'] = int((prefixes['split'] == split).sum())

    print(f"Outputs saved to '{output_directory}/'")
    print(f"Cases    – train: {counts['n_train']}  val: {counts['n_val']}  test: {counts['n_test']}")
    print(f"Prefixes – train: {counts['train_prefixes']}  val: {counts['val_prefixes']}  "
          f"test: {counts['test_prefixes']}")

    # 10. Model encodings
    if encodings:
        build_encodings(output_directory, dalstm_attributes=dalstm_attributes,
                        pgtnet_attributes=pgtnet_attributes, force=True)
    return counts


# ─────────────────────────────────────────────
# Model encodings
# ─────────────────────────────────────────────

# Model -> folder of its encoding under results_per_log/<log>/.
ENCODING_DIRS = {'DALSTM': 'dalstm', 'PT': 'pt', 'GGNN': 'ggnn', 'PGTNET': 'pgtnet'}


def encoding_exists(log_dir, model):
    """True if the model's encoding (or, for models without one, the prefix
    table) has been built. meta.json is written last by every encoder."""
    if model not in ENCODING_DIRS:
        return os.path.isfile(os.path.join(log_dir, 'prefixes.parquet'))
    return os.path.isfile(os.path.join(log_dir, ENCODING_DIRS[model], 'meta.json'))


def build_encodings(log_dir, models=None, dalstm_attributes=None, pgtnet_attributes=None,
                    force=False):
    """Build the model encodings of a log from its module-1 outputs
    (events.pkl, prefixes.parquet, split_meta.json), without re-splitting.

    Parameters
    ----------
    log_dir : str
        results_per_log/<log_name>.
    models : list of str or None
        Models whose encoding to build (default: every key of ENCODING_DIRS).
    dalstm_attributes : list of str or None
        DALSTM event attributes. None = the log's entry in
        baselines/dalstm/preprocessing_config.yaml; a log without an entry
        gets no DALSTM encoding.
    pgtnet_attributes : dict or None
        PGTNet attribute lists. None = the log's file in conversion_configs/
        (rt_encoding/pgtnet_graphs.py); a log without one gets no PGTNet
        encoding.
    force : bool
        Rebuild encodings that already exist.
    """
    from rt_encoding import dalstm_tensors, ggnn_graphs, pgtnet_graphs, pt_tensors

    todo = [m for m in (models or ENCODING_DIRS) if m in ENCODING_DIRS
            and (force or not encoding_exists(log_dir, m))]
    if not todo:
        return
    log_name = os.path.basename(os.path.normpath(log_dir))
    with open(os.path.join(log_dir, 'split_meta.json')) as f:
        meta = json.load(f)
    events = pd.read_pickle(os.path.join(log_dir, 'events.pkl'))
    prefixes = pd.read_parquet(os.path.join(log_dir, 'prefixes.parquet'))

    for model in todo:
        out_dir = os.path.join(log_dir, ENCODING_DIRS[model])
        if model == 'DALSTM':
            attributes = dalstm_attributes or dalstm_tensors.event_attributes(log_name)
            if attributes is None:
                print(f"DALSTM: no event attributes configured for '{log_name}' "
                      f"(baselines/dalstm/preprocessing_config.yaml); encoding skipped.")
                continue
            dalstm_tensors.build(events, prefixes, meta, out_dir, attributes)
        elif model == 'PT':
            pt_tensors.build(events, prefixes, meta, out_dir)
        elif model == 'GGNN':
            ggnn_graphs.build(events, prefixes, meta, out_dir)
        elif model == 'PGTNET':
            attrs = pgtnet_attributes or pgtnet_graphs.attributes(log_name)
            if attrs is None:
                print(f"PGTNET: no conversion config for '{log_name}' "
                      f"(conversion_configs/); encoding skipped.")
                continue
            pgtnet_graphs.build(events, prefixes, meta, out_dir, attrs)
        print(f"{model} encoding saved to '{out_dir}/'")


# ─────────────────────────────────────────────
# Batch runner (all logs in a folder)
# ─────────────────────────────────────────────

_SUMMARY_FIELDS = ['log', 'n_train', 'train_prefixes', 'n_val', 'val_prefixes',
                   'n_test', 'test_prefixes', 'max_days', 'norm_factor_days', 'error']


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
                    print(f"  {r['log']}  train={r['n_train']} ({r['train_prefixes']} prefixes)  "
                          f"val={r['n_val']} ({r['val_prefixes']} prefixes)  "
                          f"test={r['n_test']} ({r['test_prefixes']} prefixes)")
                writer.writerow(r)
                f.flush()

    print(f"\nSummary written to '{output_file}'.")

