"""Run the frozen ML-R41 schedule, seal all fits, then unlock evaluation separately."""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from provenance import (
    HERE, REPO, SOURCE, THREADS, EVAL_FILES, fit_snapshot, provenance,
    eval_gate, local_file, schedule, sha,
)


def write_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def stamp():
    return datetime.now(timezone.utc).isoformat()


def check_deadline(phase, until):
    if not math.isfinite(until) or time.monotonic() >= until:
        raise TimeoutError(f'{phase} deadline reached')


def seal_run(root, until):
    check_deadline('seal', until)
    current = provenance()
    jobs = schedule()
    files = fit_snapshot(root, jobs, current, check=lambda: check_deadline('seal', until))
    if provenance() != current:
        raise RuntimeError('immutable inputs changed while sealing')
    check_deadline('seal', until)
    write_json(root / 'seal.json', dict(jobs=jobs, files=files, provenance=current, sealed=stamp()))
    print(sha(root / 'seal.json'), flush=True)


def batch(phase, root, approval, until):
    check_deadline(phase, until)
    initial = provenance()
    jobs = schedule()
    sealed = None
    if phase == 'fit':
        root.mkdir(exist_ok=False)
        with (root / 'jobs.txt').open('xb') as stream:
            stream.write((SOURCE / 'jobs.txt').read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
    else:
        sealed = eval_gate(root, approval, check=lambda: check_deadline(phase, until))
        if any(os.path.lexists(root / f'run_{seed}' / name) for _, seed in jobs for name in EVAL_FILES):
            raise RuntimeError('evaluation outputs already exist')
    env = os.environ | THREADS | {'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
                                 'PYTHONPATH': str(REPO / 'src')}
    env.pop('PYTHONOPTIMIZE', None)
    env.pop('PYTHONPYCACHEPREFIX', None)
    queued, running, results = deque(jobs), {}, []
    statusfile = root / f'{phase}-progress.jsonl'
    journal = statusfile.open('x', encoding='utf-8')
    failure = None

    def event(row):
        journal.write(json.dumps(row, allow_nan=False) + '\n')
        journal.flush()
        os.fsync(journal.fileno())

    def outcome(job, status, **extra):
        row = dict(regime=job[0], seed=job[1], status=status, utc=stamp(), **extra)
        results.append(row)
        event(row)

    try:
        while queued or running:
            check_deadline(phase, until)
            while queued and len(running) < 2:
                check_deadline(phase, until)
                job = queued.popleft()
                regime, seed = job
                command = [sys.executable, '-B', str(HERE / 'run.py'), '--phase', phase, '--run-dir', str(root),
                           '--seed', str(seed), '--regime', regime, '--out', str(root / f'run_{seed}'),
                           '--deadline-monotonic', repr(until)]
                if approval is not None:
                    command += ['--approval', str(approval), '--seal-sha', sealed[1], '--approval-sha', sealed[2]]
                try:
                    with (root / f'{phase}_{seed}.log').open('xb') as log:
                        proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=log,
                                                stderr=subprocess.STDOUT, start_new_session=True)
                except Exception as exc:
                    outcome(job, 'launch_failed', reason=repr(exc))
                    raise
                running[job] = proc
                event(dict(regime=regime, seed=seed, status='started', utc=stamp()))
            for job, proc in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                check_deadline(phase, until)
                done_path = root / f'run_{job[1]}' / f'{phase}-done.json'
                del running[job]
                if rc != 0 or not local_file(done_path):
                    outcome(job, 'failed', exit_code=rc)
                    raise RuntimeError(f'{phase} failed for {job}: code {rc}; see worker log')
                outcome(job, 'completed', exit_code=rc)
            if running:
                time.sleep(min(.25, max(0., until - time.monotonic())))
        if initial != provenance():
            raise RuntimeError('provenance changed during execution')
        if sealed is not None:
            if sealed != eval_gate(root, approval, seal_sha=sealed[1], approval_sha=sealed[2],
                                   check=lambda: check_deadline(phase, until)):
                raise RuntimeError('seal changed during evaluation')
        check_deadline(phase, until)
    except (Exception, KeyboardInterrupt) as exc:
        failure = repr(exc)
    finally:
        # Stop the complete process group for every worker, independent of its own timer.
        for proc in running.values():
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        cleanup_until = time.monotonic() + 2.
        for job, proc in running.items():
            try:
                proc.wait(timeout=max(0., cleanup_until - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            outcome(job, 'interrupted', exit_code=proc.returncode)
        for job in queued:
            outcome(job, 'not_run')
        journal.close()
        complete = failure is None and len(results) == 20 and all(r['status'] == 'completed' for r in results)
        write_json(root / f'{phase}-status.json', dict(complete=complete, failure=failure,
                   jobs=results, provenance=initial, finished=stamp(),
                   **(dict(seal_sha256=sealed[1], approval_sha256=sealed[2]) if sealed else {})))
    if not complete:
        raise RuntimeError(f'{phase} incomplete: {failure}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('fit', 'seal', 'eval'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--timeout-seconds', type=float, required=True)
    parser.add_argument('--approval', type=Path)
    args = parser.parse_args()
    if (args.mode == 'eval') != (args.approval is not None):
        parser.error('--approval must be given only with eval')
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error('--timeout-seconds must be finite and positive')
    until = time.monotonic() + args.timeout_seconds
    root = args.run_dir.resolve()
    if root == HERE or root.is_relative_to(HERE):
        parser.error('--run-dir must be outside the experiment package')
    if args.mode == 'seal':
        seal_run(root, until)
    else:
        def stop(_signal, _frame):
            raise KeyboardInterrupt('received SIGTERM')
        signal.signal(signal.SIGTERM, stop)
        batch(args.mode, root, args.approval.absolute() if args.approval else None, until)


if __name__ == '__main__':
    main()
