"""Portable integrity and output helpers for the current-paper addenda."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys


def repo_root(start):
    for p in (Path(start).resolve(), *Path(start).resolve().parents):
        if (p / 'src/minimal_kan').is_dir() and (p / 'bench/src').is_dir():
            return p
    raise RuntimeError('Cannot locate the minimal-kan source tree')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    with Path(path).open('x') as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write('\n')


def new_output(path, root):
    out = Path(path).expanduser().resolve()
    if out == root or root in out.parents:
        raise ValueError('Output must be new and outside the repository')
    out.mkdir(parents=True, exist_ok=False)
    return out


def source_identity(package, manifest='source-files.json'):
    """Check every frozen file, allowing only registered exact-hash compatibility."""
    package = Path(package).resolve()
    root = repo_root(package)
    manifest_path = package / manifest
    records = read(manifest_path)
    if 'files' in records:
        records = {p: d['sha256'] for p, d in records['files'].items()}
    declared_source = read(package / 'config.json').get('source_commit')
    registry_path = Path(__file__).with_name('source-compatibility.json')
    registry = read(registry_path)
    if registry.get('schema_version') != 1 or len(registry.get('entries', [])) != 1:
        raise RuntimeError('Unrecognized source compatibility registry')
    entry = registry['entries'][0]
    if entry['path'] != 'src/minimal_kan/nn/layer.py':
        raise RuntimeError('Source compatibility is restricted to the registered layer file')
    package_name = package.relative_to(root).as_posix()
    actual = {}
    used = []
    for rel, expected in records.items():
        actual[rel] = sha(root / rel)
        if actual[rel] == expected:
            continue
        if (rel == entry['path'] and expected == entry['original_sha256']
                and actual[rel] == entry['runtime_sha256']
                and declared_source == entry['original_source_commit']
                and package_name in entry['packages']):
            used.append(entry)
        else:
            raise RuntimeError(f'Numerical source differs from the accepted run: {rel}')
    digest = hashlib.sha256(json.dumps(actual, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {
        'original_declared_source_commit': declared_source,
        'historical_source_manifest_sha256': sha(manifest_path),
        'actual_source_sha256': actual,
        'actual_source_digest_sha256': digest,
        'actual_git_revision': runner_revision(root),
        'compatibility_registry_sha256': sha(registry_path),
        'used_compatibility_entries': used,
        'status': 'exact_historical_sources' if not used else 'registered_compatible_sources',
    }


def check_sources(package, manifest='source-files.json'):
    source_identity(package, manifest)
    return repo_root(package)


def setup(package):
    root = repo_root(package)
    sys.path[:0] = [str(root / 'src'), str(root / 'bench/src')]
    return root


def check_export(package):
    package = Path(package)
    checksum_file = package / 'ARTIFACTS.sha256'
    if not checksum_file.is_file():
        raise RuntimeError('Missing package integrity manifest: ARTIFACTS.sha256')
    listed = set()
    for line in checksum_file.read_text().splitlines():
        expected, rel = line.split('  ', 1)
        if Path(rel).is_absolute() or '..' in Path(rel).parts or rel in listed:
            raise RuntimeError('Invalid or duplicate package artifact path')
        listed.add(rel)
        if sha(package / rel) != expected:
            raise RuntimeError(f'Package artifact changed: {rel}')
    actual = {p.relative_to(package).as_posix() for p in package.rglob('*')
              if p.is_file() and p != checksum_file and '__pycache__' not in p.parts}
    if actual != listed:
        raise RuntimeError('Package artifact inventory differs from its manifest')
    manifest = read(package / 'compact-provenance.json')
    if manifest.get('schema_version') != 1:
        raise RuntimeError('Unrecognized compact-reference provenance')
    for rel, expected in manifest['retained_reference_sha256'].items():
        if sha(package / rel) != expected:
            raise RuntimeError(f'Compact reference changed: {rel}')
    return len(manifest['retained_reference_sha256'])


def runner_revision(root):
    try:
        return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None  # Source archives need not contain .git.


def wrapper_inputs(package):
    """Freeze public execution code independently of historical numerical identities."""
    package = Path(package).resolve()
    root = repo_root(package)
    check_export(package)
    local = sorted(p for p in package.iterdir()
                   if p.is_file() and (p.suffix == '.py' or p.name == 'config.json'))
    shared = [Path(__file__).resolve(), Path(__file__).with_name('watchdog.py').resolve(),
              Path(__file__).with_name('source-compatibility.json').resolve()]
    return {
        'package_files': {p.relative_to(root).as_posix(): sha(p) for p in local},
        'shared_helpers': {p.relative_to(root).as_posix(): sha(p) for p in shared},
        'artifact_manifest_sha256': sha(package / 'ARTIFACTS.sha256'),
    }


def guard_wrapper_inputs(package, frozen):
    """Reject changes during a fresh run; historical seals are never rewritten."""
    if wrapper_inputs(package) != frozen:
        raise RuntimeError('Public runner, config, helper or package changed during execution')
