"""Reanalyse stored curves under uniform rules, without fitting or training."""
from pathlib import Path
import argparse
import json
import math
import os
import sys
import time
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'tools/paper_ml'))
from common import check_export, check_sources, new_output, read, runner_revision, write
from watchdog import run_bounded


def clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return 'Infinity' if x > 0 else '-Infinity' if x < 0 else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--verify', action='store_true', help='Compare computed numerical fields with accepted saved results')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    started = time.monotonic()
    root = check_sources(HERE, 'input-manifest.json')
    count = check_export(HERE)
    cfg = read(HERE / 'config.json')
    if not a.worker:
        out = new_output(a.output, root)
        write(out / 'controller.json', {'controller_pid': os.getpid()})
        command = [sys.executable, '-B', str(Path(__file__).resolve()),
                   '--output', str(out), '--worker']
        if a.verify:
            command.append('--verify')
        try:
            run_bounded(command, 120 - (time.monotonic() - started))
        except BaseException as exc:
            write(out / 'partial.json', {'status': 'PARTIAL_NOT_ACCEPTED',
                  'error': f'{type(exc).__name__}: {exc}'})
            raise
        return
    out = a.output.resolve()
    if read(out / 'controller.json')['controller_pid'] != os.getppid():
        p.error('The internal saved-data worker requires its live controller')
    from protocol import analyse, load_pe
    from selfcheck import run as controls
    start = time.perf_counter()
    pe = load_pe(root)
    control = controls(pe)
    rows = [json.loads(l) for l in (root / cfg['raw']).read_text().splitlines() if l.strip()]
    result = clean(analyse(rows, pe))
    if a.verify:
        reference = read(HERE / 'reference/analysis.json')
        for key in ('targets', 'cells', 'pairs', 'summary', 'sweeps'):
            if result[key] != reference[key]:
                raise RuntimeError(f'Reanalysis differs from accepted numerical field: {key}')
    result.update({'status': 'RAW_UNVALIDATED', 'controls': clean(control),
                   'source_commit': cfg.get('source_commit', '4f5f0d1ea2be8d155c6e345e569e6f92ce4ee3e2'),
                   'runner_revision': runner_revision(root), 'elapsed_seconds': time.perf_counter() - start})
    write(out / 'analysis.json', result)
    write(out / 'verification.json', {'verification': 'PASS' if a.verify else 'NOT_REQUESTED',
          'exported_files_verified': count, 'summary_rows': len(result['summary']),
          'note': 'Verification against independently accepted saved numerical fields; not a new experiment.'})
    print('Completed saved-data analysis:', len(result['summary']), 'summary rows; verification', a.verify)


if __name__ == '__main__':
    main()
