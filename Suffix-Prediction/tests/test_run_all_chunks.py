"""run_all_chunks: logs x models x train sets x run ids on a worker pool (Task 7)."""
import os

from conftest import make_synthetic_log
from results_collector import collect_results
from run_all_chunks import run_all, train_set_names


def test_train_set_names():
    assert train_set_names(3) == ['full', 'chunk1of3', 'chunk2of3', 'chunk3of3']


def test_run_all_trains_skips_and_survives_errors(tmp_path):
    (tmp_path / 'Logs').mkdir()
    make_synthetic_log().to_csv(tmp_path / 'Logs' / 'synth.csv', index=False)
    progress = tmp_path / 'progress.log'
    kw = dict(models=['SuTraN_NDA'], workers=2, root=str(tmp_path),
              progress_file=str(progress), num_epochs=1)

    # 1) Preprocesses the log (no tensors yet), then trains 3 jobs.
    run_all(run_ids=[1], event_logs=['synth'],
            train_sets=['full', 'chunk1of2', 'chunk2of2'], **kw)
    log_dir = tmp_path / 'results_per_log' / 'synth'
    assert (log_dir / 'train_tensordataset.pt').is_file()
    for ts in ['full', 'chunk1of2', 'chunk2of2']:
        assert (log_dir / f'SUTRAN_NDA_{ts}_run1' / 'TEST_SET_RESULTS' / 'averaged_results.pkl').is_file()
    text = progress.read_text()
    assert text.count('DONE') == 3 and 'ERROR' not in text

    # 2) Second invocation: every finished job is skipped; a bad train set
    #    errors without stopping the pool; a log without data is skipped.
    progress.unlink()
    run_all(run_ids=[1], event_logs=['synth', 'no_such_log'],
            train_sets=['full', 'chunk1of2', 'chunk2of2', 'chunk3of2'], **kw)
    text = progress.read_text()
    assert text.count('RUNNING') == 1           # only the bad train set ran
    assert text.count('ERROR') == 1 and 'train_set=chunk3of2' in text
    assert text.count('DONE') == 0

    # 3) Checkpoint B: the collector turns the 3 finished runs into 3 rows.
    df = collect_results(root=str(tmp_path))
    assert sorted(df['train_set']) == ['chunk1of2', 'chunk2of2', 'full']
    assert df['test_DL_sim'].notna().all() and df['test_MAE_RRT_min'].notna().all()
    assert (tmp_path / 'chunk_results.csv').is_file()
