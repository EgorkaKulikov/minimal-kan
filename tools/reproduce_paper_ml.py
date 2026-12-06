#!/usr/bin/env python3
"""Verify/replay saved data and render the current four tables and two figures offline.

No new fitting, training or timing. Requires a source checkout, Python >=3.12,
NumPy, PyTorch, SciPy, mpmath, PyYAML and Matplotlib; no TeX or forecasting data.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'src'), str(ROOT / 'bench/src')]
from paper_ml.common import new_output, runner_revision, source_identity
from paper_ml import tables

SOURCE = '4f5f0d1ea2be8d155c6e345e569e6f92ce4ee3e2'
PACKAGES = {'n20':'heterogeneous-edges/paper-n20-validation',
            'validation80':'structure-classes/paper-validation80',
            'unified':'param-efficiency/paper-unified-analysis'}


def verification(out, key, rel):
    folder = ROOT / 'experiments' / rel
    destination = out / 'verification' / key
    command = [sys.executable, '-B', str(folder / ('run.py' if key == 'unified' else 'verify.py'))]
    if key == 'unified':
        command.append('--verify')
    command += ['--output', str(destination)]
    log = out / 'verification' / f'{key}.log'
    with log.open('x') as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=180)
    result = tables.read(destination / 'verification.json')
    tables.require(result['verification'] == 'PASS', f'Verification did not pass: {key}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', '--output', type=Path, required=True, help='NEW directory outside this checkout')
    args = parser.parse_args()
    out = new_output(args.out, ROOT)
    (out / 'verification').mkdir()
    (out / 'tables').mkdir()
    (out / 'figures').mkdir()
    versions = {name:importlib.metadata.version(name) for name in ['numpy','torch','scipy','mpmath','PyYAML','matplotlib']}
    source_inputs = ['experiments/heterogeneous-edges/results/raw/E12-hetero.json',
                     'experiments/heterogeneous-edges/results/raw/E12-revision.json',
                     'experiments/input-derivatives/results/raw/full.jsonl',
                     'experiments/forecasting-calendar-edges/results/raw/full.jsonl',
                     'experiments/edge-evaluation-cost/results/raw/time12c.jsonl',
                     'experiments/param-efficiency/results/raw/L/full.jsonl']
    source_inputs += [f'experiments/{rel}/ARTIFACTS.sha256' for rel in PACKAGES.values()]
    source_inputs += ['tools/reproduce_paper_ml.py', 'tools/paper_ml/common.py',
                      'tools/paper_ml/tables.py', 'tools/paper_ml/figures.py',
                      'tools/paper_ml/watchdog.py', 'tools/paper_ml/source-compatibility.json']
    input_hashes = {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_inputs}
    runtime_sources = {key:source_identity(ROOT / 'experiments' / PACKAGES[key])
                       for key in ('n20', 'validation80')}
    verified = {key:verification(out, key, rel) for key, rel in PACKAGES.items()}
    analysis = tables.read(out / 'verification/unified/analysis.json')
    tables.table_one(ROOT, out / 'tables', verified['n20'])
    tables.table_two(out / 'tables', analysis)
    tables.table_three(ROOT, out / 'tables', verified['validation80'])
    tables.table_four(ROOT, out / 'tables')
    with tempfile.TemporaryDirectory(prefix='paper-ml-matplotlib-') as cache:
        os.environ['MPLCONFIGDIR'] = cache
        import matplotlib
        matplotlib.use('Agg')
        matplotlib.rcParams['text.usetex'] = False
        from matplotlib import pyplot as plt
        from paper_ml import figures
        figure_meta = [figures.derivatives(ROOT, out / 'figures', plt), figures.timing(ROOT, out / 'figures', plt)]
    if any(hashlib.sha256((ROOT/p).read_bytes()).hexdigest() != expected
           for p, expected in input_hashes.items()):
        raise RuntimeError('A renderer input or execution helper changed during reproduction')
    if runtime_sources != {key:source_identity(ROOT / 'experiments' / PACKAGES[key])
                           for key in ('n20', 'validation80')}:
        raise RuntimeError('Numerical sources changed during reproduction')
    provenance = {'status':'stored-result reproduction, not new scientific acceptance',
                  'original_numerical_source':SOURCE, 'runner_revision':runner_revision(ROOT),
                  'runtime_source_identities':runtime_sources,
                  'python':sys.version.split()[0], 'versions':versions,
                  'inputs_sha256':input_hashes,
                  'figures':figure_meta,
                  'limits':['Historical timing cost proxies do not certify equal accuracy of exact timed configurations.',
                            'Historical depth/residual series remain preliminary and are not replaced by validation80.',
                            'Timing and old raw-to-analysis results remain historical, not rerun under the unified protocol.']}
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2, allow_nan=False) + '\n')
    with (out / 'ARTIFACTS.sha256').open('x') as stream:
        for path in sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'ARTIFACTS.sha256'):
            stream.write(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + path.relative_to(out).as_posix() + '\n')
    print('PASS: replayed accepted addenda, rendered Tables 1-4 and Figures 1-2; no fitting/training/timing')
    print(out)


if __name__ == '__main__':
    main()
