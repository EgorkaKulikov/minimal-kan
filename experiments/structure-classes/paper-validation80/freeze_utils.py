"""Portable frozen-input helpers; historical oversight records are not required."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'experiments/_support'))
from common import check_sources, source_identity, runner_revision, wrapper_inputs
THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
               'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def snapshot(config):
    import importlib.metadata
    root = check_sources(HERE)
    versions = {k: importlib.metadata.version(k) for k in config['versions']}
    if versions != config['versions']:
        raise RuntimeError('Fresh runs require the published numerical package versions')
    return {'numerical_source_commit': config['source_commit'], 'runner_revision': runner_revision(root),
            'versions': versions, 'sources': read_json(HERE / 'source-files.json'),
            'runtime_source_identity': source_identity(HERE),
            'public_wrapper_inputs': wrapper_inputs(HERE)}


def guard(config, out):
    frozen = read_json(out / 'frozen.json')
    if frozen['config'] != config or frozen['environment'] != snapshot(config):
        raise RuntimeError('Config or numerical sources changed during fresh training')
    return frozen
