"""Read raw curves and apply the original P_epsilon computation verbatim."""
from collections import defaultdict
import importlib.util
import math
from pathlib import Path
import sys
from aggregation import GRID, compare, best_polynomial, summary

BASES = ('B','bspl3','cheb','fourier','fourier_per','rbf')
EPS = (1e-3,1e-5)
SEEDS = tuple(range(1,11))

def load_pe(repo):
    p = Path(repo) / 'bench/src/minimal_kan_bench/lsq/peps.py'
    spec = importlib.util.spec_from_file_location('mlr19_original_peps',p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def state(nodes):
    computed = [r['P_budget'] for r in nodes]
    assert computed == list(GRID[:len(computed)]), ('not a grid prefix',computed)
    if computed[-1] == GRID[-1]: return 'complete'
    last = [r.get('final',[]) if r.get('status')=='ok' else [] for r in nodes[-3:]]
    if len(nodes)>=3 and all({r['seed'] for r in rows}==set(SEEDS) and all(r.get('status')=='ok' and r['rmse']<=1e-5 for r in rows) for rows in last):
        return 'stopped'
    return 'partial'

def curves(nodes):
    st = state(nodes)
    present = {f['seed'] for r in nodes for f in r.get('final',[])}
    assert present.issubset(set(SEEDS)),present
    out = []
    for seed in SEEDS:
        cv=[]
        for r in nodes:
            fs=[f for f in r.get('final',[]) if f['seed']==seed]
            assert len(fs)<=1
            f=fs[0] if fs else None
            err=f['rmse'] if f and f.get('status')=='ok' else None
            cv.append((r['P_budget'],err))
        if st=='partial':cv += [(p,None) for p in GRID[len(nodes):]]
        out.append(cv)
    return st,out

def analyse(raw_rows, pe):
    by=defaultdict(list)
    for r in raw_rows:
        if not r['target'].startswith('c_'):continue
        assert r['cls']=='mixed', ('unexpected class',r['cls'])
        by[r['target'],r['method']].append(r)
    targets=sorted({t for t,m in by})
    assert len(targets)==12,targets
    cells={}; provenance={}
    for (t,m),nodes in sorted(by.items()):
        nodes.sort(key=lambda r:r['P_budget'])
        st,cvs=curves(nodes)
        provenance[t+'|'+m]={'state':st,'last_computed':nodes[-1]['P_budget'],'seeds':list(SEEDS)}
        for eps in EPS:
            ps=[pe.p_eps(cv,eps,complete=True) for cv in cvs]
            cells[t,m,eps]=ps
    pairs={}; summaries=[]
    for eps in EPS:
        for b in BASES:
            rows={t:compare(cells[t,'phi_hat',eps],cells[t,b,eps]) for t in targets}
            pairs[f'{b}|{eps:g}']=rows
        best={t:best_polynomial({b:pairs[f'{b}|{eps:g}'][t] for b in ('B','bspl3')}) for t in targets}
        pairs[f'best_poly|{eps:g}']=best
        for b in ('B','best_poly','cheb','fourier','fourier_per','rbf'):
            summaries.append(dict(method=b,eps=eps,**summary(list(pairs[f'{b}|{eps:g}'].values()))))
    serial_cells={f'{t}|{m}|{eps:g}':{'pe':[x.__dict__ for x in ps]} for (t,m,eps),ps in cells.items()}
    return dict(targets=targets,cells=serial_cells,pairs=pairs,summary=summaries,sweeps=provenance)
