"""Paired metrics and frozen decisions; independent of the fitting code."""
import numpy as np

REFS = ('tri297', 'tri81', 'b2')
TOLERANCES = (1e-4, 1e-5)


def paired(ms, ref):
    if len(ms) != 10 or len(ref) != 10 or np.any(ref <= 0):
        raise ValueError('invalid paired errors')
    return dict(reduction=float(np.median(1 - ms / ref)), wins=int(np.sum(ms < ref)))


def effect(summary, ks):
    cells = []
    for k in ks:
        p = next(g['paired']['tri297'] for g in summary if
                 (g['scale'], g['k'], g['m']) == ('balanced', k, 16))
        cells.append(p['reduction'] >= .20 and p['wins'] >= 8)
    return dict(by_k=dict(zip(map(str, ks), cells, strict=True)),
                passes=any(a and b for a, b in zip(cells, cells[1:])))


def stats(seq):
    q1, median, q3 = np.quantile(seq, [.25, .50, .75], method='linear')
    return dict(median=float(median), q1=float(q1), q3=float(q3), iqr=float(q3-q1))


def summarize(rows, groups, seeds, methods, field):
    index = {(r['scale'], r['k'], r['m'], r['seed'], r['method']): r for r in rows}
    keys = {(s,k,m,seed,tag) for s,k,m in groups for seed in seeds for tag in methods}
    if len(index) != len(rows) or index.keys() != keys:
        raise ValueError('missing, unexpected or duplicated scientific cells')
    summary = []
    for s,k,m in groups:
        def series(tag, key):
            return np.array([index[s,k,m,seed,tag][key] for seed in seeds])
        y = {tag: series(tag, field) for tag in methods}
        if any(not np.isfinite(e).all() or np.any(e < 0) for e in y.values()):
            raise ValueError('invalid group RMSE')
        row = dict(scale=s, k=k, m=m, rmse={tag: stats(e) for tag,e in y.items()},
                   paired={tag: paired(y['ms'], y[tag]) for tag in REFS})
        if field == 'val':
            if np.any(y['tri297'] > y['tri81']):
                raise ValueError('non-nested Tri validation fit')
            last = int(np.sum(series('tri297', 'tri_step') == 32))
            longer = paired(y['tri297'], y['tri81'])['reduction']
            row['tri_budget'] = dict(last297=last, last81=int(np.sum(series('tri81', 'tri_step') == 8)),
                                     median_reduction=longer, flagged=last >= 3 or longer >= .05)
        summary.append(row)
    return summary


def compactness(summary, ks, methods, profile):
    if profile != 'full':
        return None
    return {str(k): {str(tol): {tag: min((2*g['m'] for g in summary
             if g['k'] == k and g['scale'] == 'balanced' and g['rmse'][tag]['median'] <= tol),
             default=None) for tag in methods} for tol in TOLERANCES} for k in ks}
