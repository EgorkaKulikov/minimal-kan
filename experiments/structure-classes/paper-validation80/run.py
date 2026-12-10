"""Optional fresh 80-model training, with validation-only selection and sealed test."""
from pathlib import Path
import argparse
import os
import sys
import time
from freeze_utils import HERE, THREAD_VARS, guard, read_json, snapshot, utc, write_json
sys.path.insert(0, str(HERE.parents[2] / 'experiments/_support'))
from common import new_output, setup
from watchdog import run_bounded


def partial(out, error, elapsed):
    """Keep every completed artifact; incomplete work never becomes accepted."""
    if not (out / 'partial.json').exists():
        write_json(out / 'partial.json', {
            'complete': False, 'status': 'PARTIAL_NOT_ACCEPTED',
            'error': error, 'elapsed_seconds': elapsed,
            'completed_train_cells': len(list((out / 'cells').glob('*/selection-before-test.json'))),
            'completed_test_cells': len(list((out / 'cells').glob('*/result.json'))),
        })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    if os.name != 'posix':
        p.error('Optional fresh training requires POSIX process-group deadlines; stored-data verify.py does not')
    for key in THREAD_VARS:
        os.environ[key] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    root = setup(HERE)
    if args.worker:
        out = args.output.resolve()
        frozen = read_json(out / 'frozen.json')
        if frozen['controller_pid'] != os.getppid():
            p.error('The internal worker must be launched by its live controller')
        config = frozen['config']
        guard(config, out)
        from batch_compute import compute
        compute(config, out)
        guard(config, out)
        write_json(out / 'worker-finished.json', {'finished_utc': utc(), 'status': 'RAW_UNVALIDATED'})
        return

    started = time.monotonic()
    config = read_json(HERE / 'config.json')
    config['source_repo'] = str(root)
    environment = snapshot(config)
    out = new_output(args.output, root)
    write_json(out / 'frozen.json', {
        'created_utc': utc(), 'config': config, 'environment': environment,
        'controller_pid': os.getpid(),
    })
    try:
        # One deadline covers every cell, global sealing and final test evaluation.
        run_bounded([sys.executable, '-B', str(Path(__file__).resolve()),
                     '--output', str(out), '--worker'],
                    config['timeout_seconds'] - (time.monotonic() - started))
        guard(config, out)
        if not (out / 'worker-finished.json').is_file():
            raise RuntimeError('Missing end-to-end worker evidence')
        write_json(out / 'finished.json', {
            'seconds': time.monotonic() - started, 'status': 'RAW_UNVALIDATED',
            'public_wrapper_inputs': environment['public_wrapper_inputs'],
            'runtime_source_identity': environment['runtime_source_identity'],
        })
    except BaseException as exc:
        partial(out, f'{type(exc).__name__}: {exc}', time.monotonic() - started)
        raise


if __name__ == '__main__':
    main()
