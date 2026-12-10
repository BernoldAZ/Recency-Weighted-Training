"""run_all_chunks: logs x models x train sets x run ids on a worker pool (Task 7).
Ported from Suffix-Prediction/tests/test_run_all_chunks.py."""
from conftest import make_synthetic_log
from results_collector import collect_results
from run_all_chunks import run_all, train_set_names

TRAIN_SETS = ['full', 'chunk1of2', 'chunk2of2']


def test_train_set_names():
    assert train_set_names(3) == ['full', 'chunk1of3', 'chunk2of3', 'chunk3of3']


def test_run_all_trains_skips_and_survives_errors(tmp_path):
    (tmp_path / 'Logs').mkdir()
    make_synthetic_log().to_csv(tmp_path / 'Logs' / 'synth.csv', index=False)
    progress = tmp_path / 'progress.log'
    kw = dict(models=['DUMMY'], workers=2, root=str(tmp_path),
              progress_file=str(progress), num_epochs=1)

    # 1) Builds the log's data (no prefix table yet), then runs 3 jobs.
    run_all(run_ids=[1], event_logs=['synth'], n_chunks=2, **kw)
    log_dir = tmp_path / 'results_per_log' / 'synth'
    assert (log_dir / 'prefixes.parquet').is_file()
    for ts in TRAIN_SETS:
        assert (log_dir / f'DUMMY_{ts}_run1' / 'test_results.json').is_file()
    text = progress.read_text(encoding='utf-8')
    assert text.count('DONE') == 3 and 'ERROR' not in text

    # 2) Second invocation: every finished job is skipped; a bad train set
    #    errors without stopping the pool; a log without data is skipped.
    progress.unlink()
    run_all(run_ids=[1], event_logs=['synth', 'no_such_log'],
            train_sets=TRAIN_SETS + ['chunk3of2'], **kw)
    text = progress.read_text(encoding='utf-8')
    assert text.count('RUNNING') == 1           # only the bad train set ran
    assert text.count('ERROR') == 1 and 'train_set=chunk3of2' in text
    assert text.count('DONE') == 0

    # 3) Checkpoint B: the collector turns the 3 finished runs into 3 rows.
    df = collect_results(root=str(tmp_path))
    assert sorted(df['train_set']) == sorted(TRAIN_SETS)
    assert df['test_MAE_days'].notna().all()
    full = df.set_index('train_set').loc['full']
    chunks = df[df['chunk'].notna()]
    assert chunks['n_cases'].sum() == full['n_cases']
    assert chunks['n_prefixes'].sum() == full['n_prefixes']
    assert (tmp_path / 'chunk_results.csv').is_file()
