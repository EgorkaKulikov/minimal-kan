"""Descriptive post-hoc diagnostics; no model selection and no new fitting."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
from transfer import PRIMARY,paired,stats,read,write


def diagnose(root,audit):
    plan=[(r,int(s)) for r,s in (l.split() for l in (root/'jobs.txt').read_text().splitlines())]
    records=audit['records'];by={}
    for r in records:by[(r['regime'],r['seed'],r['mode'],r['rule'],r['kind'])]=r
    report={}
    for fam in dict.fromkeys(r for r,_ in plan):
        seeds=[s for f,s in plan if f==fam];mstats={};sel=[read(root/f'run_{s}'/'selected_before_test.json') for s in seeds];cov=[read(root/f'run_{s}'/'coverage_before_test.json')['selected'] for s in seeds];vr=[read(root/f'run_{s}'/'regularization_before_test.json')['selected'] for s in seeds]
        def rows(m,rule='coverage',kind='jump'):return [by[(fam,s,m,rule,kind)] for s in seeds]
        def metric(m,k,rule='coverage',kind='jump'):return [r[k] for r in rows(m,rule,kind)]
        for m in PRIMARY:
            a=[r[m] for r in sel];rc=rows(m);rv=rows(m,'validation','jump');weights=[r['weight'] for r in rc];outside=[r['outside_squared_error']/r['total_squared_error'] if r['total_squared_error']>0 else 0. for r in rc]
            mstats[m]=dict(mixed_hidden=sum(len(set(r['spaces']))>1 for r in a),mixed_output=sum(r['pair'][0]!=r['pair'][1] for r in a),output_pairs=dict(Counter('/'.join(map(str,r['pair'])) for r in a)),hidden_patterns=dict(Counter('/'.join(map(str,r['spaces'])) for r in a)),weights=dict(Counter(map(str,weights))),coverage_weight_changes=sum(x['weight']!=y['weight'] for x,y in zip(rc,rv)),coverage_vs_validation=paired([r['test'] for r in rc],[r['test'] for r in rv]),outside_sse_fraction=stats(outside),validation_rmse=stats([r['val'] for r in rc]),test_train_ratio=stats([r['test']/r['train'] for r in rc]),grid_to_test_ratio=stats([r['grid_rmse']/r['test'] for r in rc]),max_grid_seed=seeds[int(np.argmax([r['grid_max_abs'] for r in rc]))])
        stage1=paired([r['independent']['val'] for r in sel],[r['common_budget']['val'] for r in sel]);stage2=paired([r['adaptive_all']['val'] for r in sel],[r['adaptive_common_output']['val'] for r in sel]);stage3=paired([r['alternating_all']['val'] for r in sel],[r['alternating_common_output']['val'] for r in sel]);pair_changes=sum(r['alternating_all']['pair']!=r['adaptive_all']['pair'] for r in sel)
        frozen_vs={m:{k:paired(metric('frozen_output_budget',k),metric(m,k)) for k in ('test','grid_rmse','grid_max_abs')} for m in PRIMARY[:2]}
        unique_fits=[]
        for s in seeds:
            candidates=read(root/f'run_{s}'/'candidates_before_test.json');rr=[r for v in candidates.values() for r in v];assert len(rr)==193;unique_fits.extend(rr)
        report[fam]=dict(seeds=seeds,models=mstats,stage1_independent_vs_common_validation=stage1,stage2_all_vs_common_validation=stage2,stage3_all_vs_common_validation=stage3,output_pair_changes=pair_changes,frozen_vs_controls=frozen_vs,unique_fits=dict(count=len(unique_fits),cap_terminations=sum(r['termination']==0 for r in unique_fits),nfev=sum(r['nfev'] for r in unique_fits)))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();write(a.out,diagnose(a.runs,read(a.runs/'coverage_audit.json')))
