"""Prepare and run an isolated pooled-start extension of transfer v1.1."""
import argparse, hashlib, json, os, platform, sys, tempfile, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scipy
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from transfer import prepare, replace, sha, read, write, launch, stats, paired, PIN, costs
from transfer_targets import ORDER, SEEDS as TRANSFER_SEEDS, OLD_SEEDS
MODES=('alternating_common_output','alternating_fixed_hidden','alternating_all','frozen_output_budget','pooled_all')
def jobs(series):
    if series=='pilot':return [(r,530001+i*1000) for i,r in enumerate(ORDER)]
    if series=='confirm':return [(r,540001+i*1000+j) for i,r in enumerate(ORDER) for j in range(10)]
    raise ValueError(series)
SEEDS=[s for series in ('pilot','confirm') for _,s in jobs(series)]
streams=[s+d for s in (*OLD_SEEDS,*TRANSFER_SEEDS,*SEEDS) for d in (0,100,200)]
assert len(streams)==len(set(streams))

def stage_sources(repo,stage):
    # Reuse the v1.1 source verification and exact source substitutions.
    original=prepare(repo,stage,'confirm')
    run=stage/'run.py';s=run.read_text();s=replace(s,'SEEDS='+repr(TRANSFER_SEEDS),'SEEDS='+repr(SEEDS))
    # Keep the original 193 physical fits and their ordering unchanged.
    anchor="    dump(a.out/'candidates_before_test.json',"
    added='''    # Pooled-start path: 45 initial fits (shared with controls), then 16+5.
    pool_start=min(cands+extra,key=lambda r:r['val'])
    selections['pooled_hidden'],pool_trace,pool_snap=stage2(pool_start,True,7000)
    pool_inc=pool_snap[-1];pool_screen=[];best_screens=[]
    for pair in product(range(5),repeat=2):
        scores=[]
        for j,r in enumerate(pool_snap):
            h=np.asarray(r['h']);sp=r['spaces'];Dt=design(xt,sp);Dv0=design(xv,sp)
            _,_,_,c,_,_=linear_fit(h,pair,Dt)
            scores.append(dict(pair=list(pair),snapshot=j,val=rmse(yv,outmat(hidden(Dv0,h),pair)@c)))
        pool_screen.extend(scores);best_screens.append(min(scores,key=lambda r:r['val']))
    top=sorted(best_screens,key=lambda r:(r['val'],r['pair']))[:5]
    pool_final=[]
    for item in top:
        pair=tuple(item['pair']);j=item['snapshot'];r=pool_snap[j]
        pool_final.append(fit(pair,r['alpha'],f'revisit_pool_{pair[0]}_{pair[1]}_s{j}',tuple(r['spaces']),U.T@np.asarray(r['h'])))
    selections['pooled_all']=min([pool_inc]+pool_final,key=lambda r:r['val'])
    extra_traces['pooled_all']=pool_final;screen_traces['pooled_all']=pool_screen
    print('pooled',a.seed,pool_start['pair'],pool_start['val'],selections['pooled_all']['val'],flush=True)
'''
    s=replace(s,anchor,added+anchor)
    s=replace(s,"'adaptive_common_output':comadapt,**extra_traces}","'adaptive_common_output':comadapt,'pooled_hidden':pool_trace,**extra_traces}")
    s=replace(s,"('adaptive_common_output',comadapt)]}","('adaptive_common_output',comadapt),('pooled_hidden',pool_trace)]}")
    s=replace(s,"cands+adapt+comadapt+sum(extra_traces.values(),[])","cands+adapt+comadapt+pool_trace+sum(extra_traces.values(),[])")
    # Distinguish the new protocol in local run metadata.
    s=replace(s,"status='fixed prospective protocol'","status='pooled-start prospective protocol v1 (45+16+5) and original controls'")
    compile(s,str(run),'exec');run.write_text(s)
    # Add independent reconstruction of the new path, preserve original checks.
    audit=stage/'audit_base.py';s=audit.read_text()
    s=replace(s,"STAGE=['adaptive_all','fixed_hidden_budget','adaptive_common_output']","STAGE=['adaptive_all','fixed_hidden_budget','adaptive_common_output','pooled_hidden']")
    s=replace(s,"MODES+=STAGE3","MODES+=STAGE3+['pooled_hidden','pooled_all']")
    s=replace(s,"inc=derived['common_budget'] if mode=='adaptive_common_output' else derived['independent']","inc=min(pairs+extra,key=lambda r:r['val']) if mode=='pooled_hidden' else (derived['common_budget'] if mode=='adaptive_common_output' else derived['independent'])")
    code='''        ss=snapshots['pooled_hidden'];sc=screens['pooled_all'];rr=cands['pooled_all']
        assert len(sc)==125 and len(rr)==5
        best_screens=[];rebuilt_best=[]
        for idx,pair in enumerate(product(range(5),repeat=2)):
            group=sc[5*idx:5*idx+5];assert all(x['pair']==list(pair) and x['snapshot']==j for j,x in enumerate(group))
            rebuilt=[]
            for x,state in zip(group,ss):
                A=outmat(hidden(D[0],state),pair);Av=outmat(hidden(D[1],state),pair)
                M=np.vstack([A,np.sqrt(512*RIDGE)*np.eye(P)])
                c=la.lstsq(M,np.r_[yt,np.zeros(P)],lapack_driver='gelsd')[0]
                v=rmse(yv,Av@c);delta=abs(v-x['val']);assert delta<1e-10
                max_screen_delta=max(max_screen_delta,delta);screen_count+=1;rebuilt.append(v)
            chosen=min(group,key=lambda x:x['val']);assert rebuilt[chosen['snapshot']]<=min(rebuilt)+1e-10
            best_screens.append(chosen);rebuilt_best.append(min(rebuilt))
        top=sorted(best_screens,key=lambda x:(x['val'],x['pair']))[:5]
        limit=sorted(rebuilt_best)[4]
        for item,r in zip(top,rr):
            pair=item['pair'];j=item['snapshot'];idx=5*pair[0]+pair[1]
            assert rebuilt_best[idx]<=limit+1e-10
            assert r['pair']==pair and r['spaces']==ss[j]['spaces'] and r['start']==f'revisit_pool_{pair[0]}_{pair[1]}_s{j}'
        derived['pooled_all']=min([ss[-1]]+rr,key=lambda r:r['val'])
'''
    s=replace(s,'        assert all(derived[k]==sel[k] for k in MODES)',code+'        assert all(derived[k]==sel[k] for k in MODES)')
    s=replace(s,'STAGE+STAGE3],[])','STAGE+STAGE3+[\'pooled_all\']],[])')
    compile(s,str(audit),'exec');audit.write_text(s)
    return original,{p.name:sha(p.read_bytes()) for p in sorted(stage.glob('*.py'))}

def report(root,plan):
    base=read(root/'base_audit.json');cov=read(root/'coverage_audit.json');n=len(plan)
    assert base['complete'] and cov['complete']
    assert base['candidate_count']==214*n and base['screen_count']==375*n
    assert base['selected_count']==13*n and cov['score_candidates_checked']==208*n and len(cov['records'])==65*n
    assert all(r['clip']==0 for r in cov['records'])
    rows=costs(root,plan);summary={};contrasts=[]
    for family in dict.fromkeys(r for r,_ in plan):
        seeds=[s for r,s in plan if r==family];by={};data={};comparisons={}
        for mode in MODES:
            rr=[r for r in cov['records'] if r['regime']==family and r['mode']==mode and r['rule']=='coverage' and r['kind']=='jump'];mapping={r['seed']:r for r in rr};assert len(rr)==len(mapping)==len(seeds) and set(mapping)==set(seeds)
            by[mode]={k:[mapping[s][k] for s in seeds] for k in ('test','grid_rmse','grid_max_abs','max_abs_error')};data[mode]={k:stats(v) for k,v in by[mode].items()}
        for control in MODES[:-1]:
            comparisons[control]={k:paired(by['pooled_all'][k],by[control][k]) for k in by[control]}
            if control in ('alternating_all','alternating_common_output'):contrasts.append(comparisons[control]['test'])
        diagnostics=[]
        for s in seeds:
            d=root/f'run_{s}';c=read(d/'candidates_before_test.json');pool=c['pairs']+c['common_restarts'];states=pool+c['pooled_hidden']+c['pooled_all'];assert len(pool)==45 and len(states)==66 and len(c['pooled_all'])==5
            rows.append(dict(family=family,seed=s,mode='pooled_all',fit_count=66,**{k:sum(r[k] for r in states) for k in ('nfev','njev','calls','jcalls')},cap_terminations=sum(r['termination']==0 for r in states),screen_ls=125,total_split_seconds=read(d/'results.json')['seconds']))
            sel=read(d/'selected_before_test.json');start=min(pool,key=lambda r:r['val']);diagnostics.append(dict(seed=s,start_pair=start['pair'],start_label=start['start'],start_val=start['val'],independent_start_val=sel['independent']['val'],common_start_val=sel['common_budget']['val'],pooled_val=sel['pooled_all']['val'],original_val=sel['alternating_all']['val'],common_val=sel['alternating_common_output']['val'],pooled_pair=sel['pooled_all']['pair'],pooled_hidden_spaces=sel['pooled_all']['spaces']))
        summary[family]=dict(seeds=seeds,statistics=data,pooled_vs=comparisons,diagnostics=diagnostics)
    adjusted=0.
    for i,item in enumerate(sorted(contrasts,key=lambda x:x['sign_p'])):
        adjusted=max(adjusted,min(1.,(len(contrasts)-i)*item['sign_p']));item['holm_p']=adjusted
    write(root/'costs.json',rows);write(root/'primary_summary.json',summary)

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=HERE.parents[3]);p.add_argument('--series',choices=('pilot','confirm'),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=1);p.add_argument('--pilot-dir',type=Path);p.add_argument('--prepare-only',action='store_true');a=p.parse_args();assert a.workers>0
    repo=a.repo.resolve();root=a.out.resolve();root.mkdir(parents=True,exist_ok=False);stage=root/'_frozen';orig,hashes=stage_sources(repo,stage);plan=jobs(a.series)
    identity={f.name:sha(f.read_bytes()) for f in (HERE/'pooled.py',HERE/'PROTOCOL.md',HERE.parent/'transfer.py',HERE.parent/'transfer_targets.py',HERE.parent/'PROTOCOL.md')}
    # Two protocol files share a basename: store both under unambiguous names.
    identity['pooled_protocol']=sha((HERE/'PROTOCOL.md').read_bytes());identity['transfer_protocol']=sha((HERE.parent/'PROTOCOL.md').read_bytes())
    write(root/'manifest.json',dict(series=a.series,pin=PIN,identity=identity,original_source_hashes=orig,source_hashes=hashes,python=sys.version,platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__))
    (root/'jobs.txt').write_text(''.join(f'{r} {s}\n' for r,s in plan))
    if a.prepare_only:return
    if a.series=='confirm':
        assert a.pilot_dir is not None
        prior=read(a.pilot_dir/'manifest.json');assert prior['identity']==identity and prior['source_hashes']==hashes and prior['series']=='pilot' and read(a.pilot_dir/'complete.json')==dict(passed=True,series='pilot',splits=4)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    def one(job):
        r,s=job;code=launch([sys.executable,str(stage/'run.py'),'--repo',str(repo),'--regime',r,'--seed',str(s),'--out',str(root/f'run_{s}')],root/f'run_{s}.log',env);return dict(family=r,seed=s,returncode=code)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:statuses=list(pool.map(one,plan))
    write(root/'job_status.json',statuses)
    if any(r['returncode'] for r in statuses):raise RuntimeError('Incomplete jobs, retained')
    for script,name in (('audit_base.py','base_audit.json'),('audit_coverage.py','coverage_audit.json')):
        if launch([sys.executable,str(stage/script),'--repo',str(repo),'--runs',str(root),'--out',str(root/name)],root/(script+'.log'),env):raise RuntimeError('Audit failed: '+script)
    report(root,plan);write(root/'complete.json',dict(passed=True,series=a.series,splits=len(plan)))
if __name__=='__main__':main()
