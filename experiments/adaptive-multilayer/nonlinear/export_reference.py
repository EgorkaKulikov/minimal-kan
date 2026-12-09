"""Export compact reference records from a complete audited raw run directory.
No model selection or fitting. The raw run directory is reconstructible via README.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def export(runs, out):
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(r, int(s)) for r, s in (line.split() for line in (runs/'jobs.txt').read_text().splitlines())]
    assert len(jobs) == 20 and len(set(jobs)) == 20
    base = read(runs/'base_audit.json')
    cov = read(runs/'coverage_audit.json')
    assert base['complete'] and cov['complete']
    assert base['candidate_count'] == 3860 and base['screen_count'] == 5000
    assert cov['score_candidates_checked'] == 3520 and len(cov['records']) == 1100
    assert all(row['clip'] == 0 for row in cov['records'])
    by = {}
    fits = []
    hashes = []
    selected = []
    modes = ('alternating_common_output', 'alternating_fixed_hidden', 'alternating_all', 'frozen_output_budget')
    for regime, seed in jobs:
        folder = runs/f'run_{seed}'
        base_rows = read(folder/'results.json')
        states = read(folder/'selected_before_test.json')
        final = read(folder/'coverage_before_test.json')['selected']
        by[seed] = {row['mode']: row for row in base_rows['rows']}
        fits.append({k: v for k, v in base_rows.items() if k != 'rows'})
        for mode in modes:
            s = states[mode]
            c = final[mode]['jump']
            selected.append(dict(seed=seed, regime=regime, mode=mode, spaces=s['spaces'], pair=s['pair'], h=s['h'], c=c['c'], weight=c['weight'], train=c['train'], val=c['val'], score=c['score']))
        for path in sorted(folder.glob('*.json')):
            hashes.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(runs)}')
    fields = list(dict.fromkeys(k for row in cov['records'] for k in row)) + ['hidden_spaces','output_spaces']
    with (out/'results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for row in cov['records']:
            s = by[row['seed']][row['mode']]
            writer.writerow(dict(row, hidden_spaces='/'.join(s['hidden_spaces']), output_spaces='/'.join(s['spaces'])))
    with (out/'primary_selected.jsonl').open('w') as file:
        for s in selected:
            file.write(json.dumps(s, separators=(',', ':'), allow_nan=False)+'\n')
    write_json(out/'fit_counts.json', fits)
    write_json(out/'audit_summary.json', {'base': {k:v for k,v in base.items() if k not in ('summary','audit')}, 'coverage': {k:v for k,v in cov.items() if k not in ('summary','records')}, 'evaluation_records':len(cov['records'])})
    (out/'raw_run_sha256.txt').write_text('\n'.join(hashes)+'\n')
    print(f'{len(cov["records"])} evaluation records, {len(selected)} primary selected states, {len(hashes)} raw file hashes')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    export(a.runs, a.out)
