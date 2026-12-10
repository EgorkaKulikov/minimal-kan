"""Reanalyse stored curves under uniform rules, without fitting or training."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import sys
import time
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'experiments/_support'))
from common import (check_export, check_sources, source_identity, wrapper_inputs,
                    guard_wrapper_inputs, sha, new_output, read, runner_revision, write)
from watchdog import run_bounded


def clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return 'Infinity' if x > 0 else '-Infinity' if x < 0 else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def freeze_inputs():
    """One controller/worker contract for actual sources and public execution code."""
    return {'runtime_source_identity': source_identity(HERE, 'input-manifest.json'),
            'public_wrapper_inputs': wrapper_inputs(HERE)}


def guard_inputs(frozen):
    """Reject source, registry, package or helper changes before publication."""
    if source_identity(HERE, 'input-manifest.json') != frozen['runtime_source_identity']:
        raise RuntimeError('Numerical sources or registry changed during saved-data analysis')
    guard_wrapper_inputs(HERE, frozen['public_wrapper_inputs'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--verify', action='store_true', help='Compare computed numerical fields with accepted saved results')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--controller-sha256', help=argparse.SUPPRESS)
    a = p.parse_args()
    started = time.monotonic()
    root = check_sources(HERE, 'input-manifest.json')
    count = check_export(HERE)
    cfg = read(HERE / 'config.json')
    if not a.worker:
        frozen = freeze_inputs()
        out = new_output(a.output, root)
        write(out / 'controller.json', {'controller_pid': os.getpid(),
              'verify': a.verify, 'frozen_inputs': frozen})
        controller_hash = sha(out / 'controller.json')
        command = [sys.executable, '-B', str(Path(__file__).resolve()),
                   '--output', str(out), '--worker',
                   '--controller-sha256', controller_hash]
        if a.verify:
            command.append('--verify')
        try:
            run_bounded(command, 120 - (time.monotonic() - started))
            guard_inputs(frozen)
            if sha(out / 'controller.json') != controller_hash:
                raise RuntimeError('Controller contract changed during saved-data analysis')
            pending = out / 'verification-pending.json'
            report = read(pending)
            for key, value in frozen.items():
                if report.get(key) != value:
                    raise RuntimeError('Worker provenance differs from the frozen controller contract')
            if report.get('controller_sha256') != controller_hash:
                raise RuntimeError('Worker used a different controller contract')
            if (out / 'verification.json').exists():
                raise RuntimeError('Verification output already exists')
            pending.rename(out / 'verification.json')
            print('Completed saved-data analysis:', report['summary_rows'],
                  'summary rows; verification', a.verify)
        except BaseException as exc:
            write(out / 'partial.json', {'status': 'PARTIAL_NOT_ACCEPTED',
                  'error': f'{type(exc).__name__}: {exc}'})
            raise
        return
    out = a.output.resolve()
    controller_path = out / 'controller.json'
    if not a.controller_sha256 or sha(controller_path) != a.controller_sha256:
        p.error('The internal saved-data worker requires the unchanged frozen controller contract')
    controller = read(controller_path)
    if controller['controller_pid'] != os.getppid() or controller['verify'] != a.verify:
        p.error('The internal saved-data worker requires its live controller and frozen mode')
    frozen = controller['frozen_inputs']
    guard_inputs(frozen)
    from protocol import analyse, load_pe
    from selfcheck import run as controls
    start = time.perf_counter()
    pe = load_pe(root)
    control = controls(pe)
    rows = [json.loads(l) for l in (root / cfg['raw']).read_text().splitlines() if l.strip()]
    result = clean(analyse(rows, pe))
    if a.verify:
        reference = read(HERE / 'reference/accepted-summary.json')
        for key in ('targets', 'cells', 'pairs', 'summary', 'sweeps'):
            encoded = json.dumps(result[key], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
            if hashlib.sha256(encoded).hexdigest() != reference['numerical_field_sha256'][key]:
                raise RuntimeError(f'Reanalysis differs from accepted numerical field: {key}')
        if result['summary'] != reference['summary']:
            raise RuntimeError('Accepted compact summary differs')
    guard_inputs(frozen)
    if sha(controller_path) != a.controller_sha256:
        raise RuntimeError('Controller contract changed during saved-data analysis')
    result.update({'status': 'RAW_UNVALIDATED', 'controls': clean(control),
                   'source_commit': cfg.get('source_commit', '4f5f0d1ea2be8d155c6e345e569e6f92ce4ee3e2'),
                   'runner_revision': runner_revision(root), 'elapsed_seconds': time.perf_counter() - start,
                   **frozen, 'controller_sha256': a.controller_sha256})
    write(out / 'analysis.json', result)
    write(out / 'verification-pending.json', {'verification': 'PASS' if a.verify else 'NOT_REQUESTED',
          'exported_files_verified': count, 'summary_rows': len(result['summary']),
          **frozen, 'controller_sha256': a.controller_sha256,
          'note': 'Verification against independently accepted saved numerical fields; not a new experiment.'})
    print('Computed saved-data analysis:', len(result['summary']), 'summary rows; controller publication pending')


if __name__ == '__main__':
    main()
