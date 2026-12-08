"""Fit on train, freeze by validation, or replay on held-out test after separate GO."""
import argparse
import json
from pathlib import Path
import signal
import sys
import time

sys.dont_write_bytecode = True
import fit_gate as gate


def put(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def select(model, tri, cells, scales):
    rows, arrays = [], {}
    for seed in model.SEEDS:
        x, v = model.sample(seed, 0), model.sample(seed, 1)
        arrays[f'x_{seed}'], arrays[f'v_{seed}'] = x, v
        for scale, k, m in cells:
            a = scales[k] if scale == 'balanced' else 1.
            y, z = model.target(x,k,a), model.target(v,k,a)
            key = f'{scale}_{k}_{seed}'
            arrays[f'train_{key}'], arrays[f'val_{key}'] = y, z
            for method, (fit, pred) in model.fit(tri,m,x,y,v,z).items():
                rows.append(dict(fit, scale=scale, k=k, seed=seed, method=method))
                arrays[f'{key}_{m}_{method}'] = pred
    return rows, arrays


def replay(model, tri, frozen, scales):
    arrays, rows = {}, []
    points = {s: model.sample(s, 2) for s in model.SEEDS}
    for seed, x in points.items():
        arrays[f'x_{seed}'] = x
    for fit in frozen:
        s, k, m, seed, method = (fit[key] for key in ('scale','k','m','seed','method'))
        key = f'{s}_{k}_{seed}'
        x = points[seed]
        label_key = f'test_{key}'
        if label_key not in arrays:
            arrays[label_key] = model.target(x,k,scales[k] if s == 'balanced' else 1.)
        pred = model.predict(tri,method,fit,x)
        arrays[f'{key}_{m}_{method}'] = pred
        rows.append(dict(fit, test=model.C.rmse(pred, arrays[label_key])))
    return rows, arrays


def make_table(result, out):
    label = {'b2':'B2','ms':'MS','tri81':'Tri81','tri297':'Tri297'}
    methods = tuple(label)
    header = '| Scale | k | m | ' + ' | '.join(label.values()) + ' | MS / Tri297 | MS / Tri81 | MS / B2 |'
    table = ['# ML-R29: independent test sample', '',
             'RMSE: median [Q1; Q3]; comparisons: median paired reduction and wins/10.', '',
             f"Profile: `{result['profile']}`. Primary criterion: " +
             ('passed.' if result['effect']['passes'] else 'not passed.'), '',
             header, '|' + '---|'*10]
    for g in result['groups']:
        cells = [g['scale'], str(g['k']), str(g['m'])]
        for method in methods:
            r = g['rmse'][method]
            cells.append(f"{r['median']:.6g} [{r['q1']:.6g}; {r['q3']:.6g}]")
        for method in ('tri297','tri81','b2'):
            r = g['paired'][method]
            cells.append(f"{r['reduction']:.2%}; {r['wins']}/10")
        table.append('| ' + ' | '.join(cells) + ' |')
    table += ['', '## Coefficients for tolerance', '']
    if result['compactness'] is None:
        table.append('The primary profile does not estimate compactness.')
    else:
        table += ['Smallest checked 2m; n/a means the tolerance was not reached on the checked grid.', '',
                  '| k | Tolerance | B2 | MS | Tri81 | Tri297 |', '|---|---|---|---|---|---|']
        for k, thresholds in result['compactness'].items():
            for tol, counts in thresholds.items():
                cells = [k, tol, *(str(counts[m]) if counts[m] is not None else 'n/a' for m in methods)]
                table.append('| ' + ' | '.join(cells) + ' |')
    table += ['', 'Comparison at fixed budgets; optimizer convergence is not claimed.', '']
    (out/'table.md').write_text('\n'.join(table), encoding='utf-8')


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('identity','smoke','select','test'))
    p.add_argument('--tri', type=lambda s: Path(s).resolve(), required=True)
    p.add_argument('--minimal-kan', type=lambda s: Path(s).resolve(), required=True)
    p.add_argument('--profile', choices=('primary','full'))
    p.add_argument('--approval', type=Path)
    p.add_argument('--approval-sha256')
    p.add_argument('--selection', type=lambda s: Path(s).resolve())
    p.add_argument('--out', type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.stage in ('select','test') and not (a.profile and a.approval and a.approval_sha256 and a.out):
        p.error('execution requires profile, independent approval, its digest, and new output')
    if (a.stage == 'test') != (a.selection is not None):
        p.error('only test requires a frozen selection')
    return a


def authorize(args, identity):
    approval, approval_bytes = gate.read(args.approval, args.approval_sha256)
    if args.stage == 'select':
        gate.require(approval, 'select', args.profile, identity)
        return approval, approval_bytes, None, None
    # Reject the wrong kind of approval before reading the selection, and never
    # sample the test partition until all of these checks have passed.
    if approval.get('stage') != 'test' or approval.get('verdict') != 'GO':
        raise ValueError('test requires a separate GO')
    record, selection_bytes = gate.verified_selection(args.selection, identity, args.profile)
    flags = any(g['tri_budget']['flagged'] for g in record['groups'])
    gate.require(approval, 'test', args.profile, identity, gate.prov.sha(selection_bytes),
                 record['reviewer'], flags)
    return approval, approval_bytes, record, selection_bytes


def main():
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(1200)
    a = parse()
    identity, tri = gate.prepare(a)
    if a.stage == 'identity':
        print(json.dumps(identity, sort_keys=True, indent=2))
        return
    import fit_model as model
    import fit_metrics as metrics
    if a.stage == 'smoke':
        from fit_smoke import run
        run(tri)
        return
    approval, approval_bytes, frozen, selection_bytes = authorize(a, identity)
    cells = model.groups(a.profile)
    scales = model.scales()
    if frozen is not None:
        # Recompute frozen validation organization before using any held-out points.
        v = metrics.summarize(frozen['rows'], cells, model.SEEDS, model.METHODS, 'val')
        if v != frozen['groups'] or {str(k): n for k,n in scales.items()} != frozen['scales']:
            raise ValueError('frozen validation summary or scales disagree')
    start = gate.prov.make_stamp(a, model.SEEDS)
    gate.verify_state(identity, start)
    if gate.sources() != identity['sources']:
        raise ValueError('approved sources changed')
    a.out.mkdir(exist_ok=False)
    p0, p1, p2 = (a.out/n for n in ('execution-start.json','protocol.md','approval.json'))
    put(p0, start)
    p1.write_bytes((gate.HERE/'thermal-fit-method.md').read_bytes())
    p2.write_bytes(approval_bytes)
    t = time.monotonic()
    if frozen is None:
        rows, arrays = select(model, tri, cells, scales)
        field = 'val'
    else:
        (a.out/'frozen-selection.json').write_bytes(selection_bytes)
        rows, arrays = replay(model, tri, frozen['rows'], scales)
        field = 'test'
    summary = metrics.summarize(rows, cells, model.SEEDS, model.METHODS, field)
    rpath, apath = a.out/'results.json', a.out/'predictions.npz'
    model.np.savez_compressed(apath, **arrays)
    result = dict(stage=a.stage, profile=a.profile, identity=identity, rows=rows,
                  groups=summary, scales=scales, prediction_sha256=gate.prov.sha(apath.read_bytes()),
                  approval_sha256=a.approval_sha256, reviewer=approval['reviewer'],
                  seconds=time.monotonic()-t)
    outputs = [p0, p1, p2, rpath, apath]
    if field == 'test':
        approved_decision = {k: approval[k] for k in ('budget_decision', 'budget_reason')}
        result.update(effect=metrics.effect(summary, model.KS),
                      compactness=metrics.compactness(summary, model.KS, model.METHODS, a.profile),
                      selection_sha256=approval['selection_sha256'], **approved_decision)
        make_table(result, a.out)
        outputs += [a.out/'table.md', a.out/'frozen-selection.json']
    put(rpath, result)
    end = gate.prov.make_stamp(a, model.SEEDS, outputs)
    gate.verify_state(identity, start, end)
    put(a.out/'repro-stamp.json', end)
    print(json.dumps({k: v for k,v in result.items() if k not in ('rows','identity','groups')},
                     indent=2))


if __name__ == '__main__':
    main()
