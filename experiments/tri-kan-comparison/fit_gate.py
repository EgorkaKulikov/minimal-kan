"""Approval guards and provenance for the ML-R29 two-stage run."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DEV03 = HERE.parent/'development-03'
DEV04 = HERE.parent/'development-04'
sys.path.extend(map(str, (DEV03, DEV04)))
import provenance as prov

SCHEMA = 'ml-r29-review-v1'


def sources():
    out = prov.sources()
    paths = [HERE/name for name in ('thermal-fit-method.md','run_fit.py','fit_gate.py',
                                     'fit_model.py','fit_metrics.py','fit_smoke.py')]
    paths += [DEV04/'screen.py', DEV04/'screen-01/results.json',
              HERE.parent/'development-05/balanced-sensitivity.md']
    out.update({str(p.relative_to(prov.ROOT)): prov.sha(p.read_bytes()) for p in paths})
    anchor = str((DEV04/'screen-01/results.json').relative_to(prov.ROOT))
    if out[anchor] != 'cb65449d407174e0eeb1afe7ebcd1449ef312891f98ccebf90555095fc18f28c':
        raise ValueError('the accepted ML-R27 source summary changed')
    return out


def prepare(args):
    identity, _, tri, _ = prov.prepare(args)
    identity['sources'] = sources()
    return identity, tri


def require(approval, stage, profile, identity, selection_digest=None, selection_reviewer=None,
            flagged=False):
    expected = (SCHEMA, stage, 'GO', profile, identity, selection_digest)
    keys = ('schema', 'stage', 'verdict', 'profile', 'identity', 'selection_sha256')
    if tuple(approval.get(k) for k in keys) != expected:
        raise ValueError(f'independent {stage} GO must match profile, identity and selection digest')
    reviewer = approval.get('reviewer')
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError('missing reviewer')
    if stage == 'test':
        if reviewer == selection_reviewer:
            raise ValueError('test reviewer must differ from the select reviewer')
        decision = 'bounded-comparison' if flagged else 'no-flag'
        note = approval.get('budget_reason')
        if approval.get('budget_decision') != decision or not isinstance(note, str) or not note.strip():
            raise ValueError('test GO lacks the required Tri-budget disposition')


def read(path, sha256):
    data = path.read_bytes()
    if prov.sha(data) != sha256:
        raise ValueError('independently supplied approval digest does not match')
    return json.loads(data), data


def verified_selection(path, identity, profile):
    data = path.read_bytes()
    record = json.loads(data)
    if (record.get('stage'), record.get('identity'), record.get('profile')) != ('select', identity, profile):
        raise ValueError('selection stage, profile, or identity differs')
    for name, expected in (('predictions.npz', record['prediction_sha256']),
                           ('approval.json', record['approval_sha256'])):
        if prov.sha(path.with_name(name).read_bytes()) != expected:
            raise ValueError(f'selection checksum mismatch: {name}')
    select_go = json.loads(path.with_name('approval.json').read_bytes())
    require(select_go, 'select', profile, identity)
    if select_go['reviewer'] != record['reviewer']:
        raise ValueError('selection reviewer disagrees with the original GO')
    early = path.with_name('execution-start.json')
    stamp = json.loads(path.with_name('repro-stamp.json').read_bytes())
    verify_state(identity, json.loads(early.read_bytes()), stamp)
    files = {(prov.ROOT/f['path']).resolve(): f['sha256'] for f in stamp['files']}
    for p in (path, early, *(path.with_name(n) for n in ('protocol.md','approval.json','predictions.npz'))):
        if files.get(p.resolve()) != prov.sha(p.read_bytes()):
            raise ValueError(f'selection stamp checksum mismatch: {p.name}')
    return record, data


def git_rows(stamp):
    return (stamp['repo'], *(stamp['extra_repos'][k] for k in ('tri','minimal-kan')))


def verify_state(identity, start, end=None):
    rows = git_rows(start)
    expected = [identity['pins'][k] for k in ('tri','ms')]
    if start['partial'] or any(row['dirty'] for row in rows[1:]) or [r['head'] for r in rows[1:]] != expected:
        raise ValueError('initial stamp unavailable or pins not clean')
    if end is not None and (end['partial'] or git_rows(end) != rows or sources() != identity['sources']):
        raise ValueError('provenance changed or became unavailable during execution')
