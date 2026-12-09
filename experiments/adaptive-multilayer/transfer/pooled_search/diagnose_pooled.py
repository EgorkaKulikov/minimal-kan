"""Post-selection diagnostics for the prespecified pooled-start path; no fitting."""
import argparse,sys
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from transfer import read,write,paired,stats
from pooled import MODES,jobs


def analyze(root):
    series=read(root/'manifest.json')['series'];plan=jobs(series);n=len(plan)
    assert read(root/'complete.json')==dict(passed=True,series=series,splits=n)
    cov=read(root/'coverage_audit.json');assert cov['complete'] and len(cov['records'])==65*n
    rows={(r['seed'],r['mode']):r for r in cov['records'] if r['rule']=='coverage' and r['kind']=='jump'}
    costs=read(root/'costs.json');out={}
    for fam in dict.fromkeys(f for f,_ in plan):
        seeds=[s for f,s in plan if f==fam];a=[]
        for s in seeds:
            d=root/f'run_{s}';c=read(d/'candidates_before_test.json');sel=read(d/'selected_before_test.json');pool=c['pairs']+c['common_restarts'];start=min(pool,key=lambda r:r['val']);p=sel['pooled_all'];o=sel['alternating_all'];com=sel['alternating_common_output']
            assert start['val']<=min(sel['independent']['val'],sel['common_budget']['val'])+1e-15
            a.append(dict(seed=s,extra_restart=start['start'].startswith('restart'),initial_pool=start['val'],initial_independent=sel['independent']['val'],initial_common=sel['common_budget']['val'],pooled_hidden=sel['pooled_hidden']['val'],pooled_final=p['val'],original_final=o['val'],common_final=com['val'],pool_pair=start['pair'],hidden_sweep_spaces=sel['pooled_hidden']['spaces'],final_spaces=p['spaces'],final_pair=p['pair'],pair_changed=p['pair']!=start['pair'],test={m:rows[s,m]['test'] for m in MODES},grid={m:rows[s,m]['grid_rmse'] for m in MODES}))
        def vector(k):return [r[k] for r in a]
        def test(m):return [r['test'][m] for r in a]
        out[fam]=dict(seeds=seeds,selected_extra_restart=sum(r['extra_restart'] for r in a),mixed_final_output=sum(r['final_pair'][0]!=r['final_pair'][1] for r in a),mixed_final_hidden=sum(len(set(r['final_spaces']))>1 for r in a),pair_changes=sum(r['pair_changed'] for r in a),final_pairs=dict(Counter('/'.join(map(str,r['final_pair'])) for r in a)),initial_vs_independent_validation=paired(vector('initial_pool'),vector('initial_independent')),final_vs_original_validation=paired(vector('pooled_final'),vector('original_final')),final_vs_common_validation=paired(vector('pooled_final'),vector('common_final')),old_error_over_10x_common=[r['seed'] for r in a if r['test']['alternating_all']>10*r['test']['alternating_common_output']],pooled_error_over_10x_common=[r['seed'] for r in a if r['test']['pooled_all']>10*r['test']['alternating_common_output']],costs={m:{k:sum(r[k] for r in costs if r['family']==fam and r['mode']==m) for k in ('fit_count','nfev','njev','calls','jcalls','cap_terminations','screen_ls')} for m in MODES},rows=a)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();write(a.out,analyze(a.runs))
