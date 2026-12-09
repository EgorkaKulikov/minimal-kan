"""Summarize all prospective splits, preserving pairing and failures."""
import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np

MODES=['B2','common_budget','independent','adaptive_all','fixed_hidden_budget','adaptive_common_output','alternating_all','frozen_output_budget','alternating_fixed_hidden','alternating_common_output']
EXT=['alternating_all','frozen_output_budget','alternating_fixed_hidden','alternating_common_output']
SOURCE=['adaptive_all','adaptive_all','fixed_hidden_budget','adaptive_common_output']
def stat(x):return {k:float(f(x)) for k,f in [('median',np.median),('q1',lambda a:np.quantile(a,.25)),('q3',lambda a:np.quantile(a,.75)),('max',np.max)]}
def paired(a,b):return dict(wins=int(np.sum(a<b-1e-13)),ties=int(np.sum(abs(a-b)<=1e-13)),losses=int(np.sum(a>b+1e-13)),paired_median_reduction_pct=float(np.median(1-a/b)*100))
def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);p.add_argument('--partial',action='store_true');a=p.parse_args()
    def read(path):return json.loads(path.read_text())
    jobs=[(r,int(s)) for r,s in (l.split() for l in (a.runs/'jobs.txt').read_text().splitlines())];assert len(jobs)==20
    summary={};missing=[]
    for reg in ('matched','detuned'):
        rows=[];states=[];base=[];vals=[]
        for r,seed in jobs:
            if r!=reg:continue
            d=a.runs/f'run_{seed}';
            if not (d/'results.json').exists():missing.append(seed);continue
            rows.append(read(d/'coverage_results.json'));states.append(read(d/'selected_before_test.json'));base.append(read(d/'results.json'));vals.append(read(d/'regularization_results.json'))
        if not rows:continue
        by={}
        for name,src,key in [('coverage_jump',rows,'jump'),('validation_jump',vals,'jump'),('original',vals,'base'),('coverage_ridge',rows,'ridge')]:
            arr={m:np.array([next(x['test'] for x in r['rows'] if x['mode']==m and x['kind']==key) for r in src]) for m in MODES}
            by[name]=dict(statistics={m:stat(v) for m,v in arr.items()},alternating_vs_controls={m:paired(arr['alternating_all'],arr[m]) for m in MODES if m!='alternating_all'},frozen_vs_controls={m:paired(arr['frozen_output_budget'],arr[m]) for m in MODES if m!='frozen_output_budget'})
        summary[reg]=dict(count=len(rows),series=by,selection={m:dict(output_pairs=dict(Counter(','.join(map(str,s[m]['pair'])) for s in states)),mixed_hidden=sum(len(set(s[m]['spaces']))>1 for s in states)) for m in MODES},pair_changes={m:sum(s[m]['pair']!=s[old]['pair'] for s in states) for m,old in zip(EXT,SOURCE)},nonlinear_nfev={m:sum(b['stage3_nfev'][m]+b['stage2_nfev'][old]+b['common_budget_nfev' if old=='adaptive_common_output' else 'independent_nfev'] for b in base) for m,old in zip(EXT,SOURCE)},additional_screen_LS={m:sum(b['stage3_screen_ls'][m] for b in base) for m in EXT},seconds_sum=sum(b['seconds'] for b in base),max_jac_error=max(b['max_jac_error'] for b in base),per_split=[dict(seed=r['seed'],**{m:next(x['test'] for x in r['rows'] if x['mode']==m and x['kind']=='jump') for m in MODES}) for r in rows])
    if missing and not a.partial:raise RuntimeError(f'missing {missing}')
    a.out.write_text(json.dumps(dict(complete=not missing,missing=missing,summary=summary),indent=2,allow_nan=False)+'\n')
    for reg,s in summary.items():
        print(reg,s['count']);z=s['series']['coverage_jump']
        for m in MODES: print(m,'median/max x1e3',*(round(z['statistics'][m][k]*1e3,6) for k in ('median','max')),'alternating_vs',z['alternating_vs_controls'].get(m,''))
        print('pair changes',s['pair_changes'],'nfev',s['nonlinear_nfev'])
if __name__=='__main__':main()
