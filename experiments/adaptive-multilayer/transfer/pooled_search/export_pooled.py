"""Export audited pooled-start runs and independently replay primary predictions."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import scipy.linalg as la
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from transfer_targets import target
from export_transfer import basis, jump, points, mesh, rmse, N, W, names
from pooled import MODES, jobs, report
from transfer import read, write


def export(root,out):
    root=root.resolve();out.mkdir(parents=True,exist_ok=False)
    manifest=read(root/'manifest.json');series=manifest['series'];plan=jobs(series);n=len(plan)
    assert read(root/'complete.json')==dict(passed=True,series=series,splits=n)
    assert [(s,int(k)) for s,k in (l.split() for l in (root/'jobs.txt').read_text().splitlines())]==plan
    base,cov=map(read,(root/'base_audit.json',root/'coverage_audit.json'))
    assert base['complete'] and cov['complete'] and base['candidate_count']==214*n and base['screen_count']==375*n
    assert cov['score_candidates_checked']==208*n and len(cov['records'])==65*n
    records=cov['records'];keys={(r['regime'],r['seed'],r['mode'],r['rule'],r['kind']):r for r in records};assert len(keys)==len(records)
    assert all(r['clip']==0 for r in records)
    # Recompute paired summaries and cost counts from source logs. No new fitting.
    summary, costs=read(root/'primary_summary.json'),read(root/'costs.json')
    report(root,plan)
    assert read(root/'primary_summary.json')==summary and read(root/'costs.json')==costs
    xg=mesh(np.linspace(-1,1,201));metrics=[];selected=[];checks=[];hashes=[];fit_status=[]
    for fam,s in plan:
        d=root/f'run_{s}';sel=read(d/'selected_before_test.json');cv=read(d/'coverage_before_test.json')['selected'];raw=read(d/'candidates_before_test.json')
        assert len(sel)==13 and sum(map(len,raw.values()))==214
        for mode,r in sel.items():
            for rec in records:
                if rec['regime']==fam and rec['seed']==s and rec['mode']==mode:
                    metrics.append(dict(rec,hidden_spaces='/'.join(names[i] for i in r['spaces']),output_spaces='/'.join(names[i] for i in r['pair'])))
        fits=[r for v in raw.values() for r in v];fit_status.append(dict(regime=fam,seed=s,nfev=sum(r['nfev'] for r in fits),calls=sum(r['calls'] for r in fits),njev=sum(r['njev'] for r in fits),jcalls=sum(r['jcalls'] for r in fits),cap_terminations=sum(r['termination']==0 for r in fits),total_fits=len(fits)))
        xt,xv,xe=[points(n,s+offset) for n,offset in ((512,0),(512,100),(4096,200))]
        yt,yv,ye,yg=[target(x,fam) for x in (xt,xv,xe,xg)]
        for mode in MODES:
            b=sel[mode];r=cv[mode]['jump'];state=dict(regime=fam,seed=s,mode=mode,spaces=b['spaces'],pair=b['pair'],h=b['h'],c=r['c'],weight=r['weight'],train=r['train'],val=r['val'],score=r['score']);selected.append(state)
            sp=b['spaces'];pair=b['pair'];h=np.array(b['h']).reshape(2,2,W);c=np.array(r['c'])
            def z(x):return np.column_stack([sum(basis(sp[2*q+j],x[:,j])@h[q,j] for j in range(2)) for q in range(2)])
            zs=[z(x) for x in (xt,xv,xe,xg)];A,Av,B,Bg=[np.column_stack([basis(i,v[:,q]) for q,i in enumerate(pair)]) for v in zs]
            rec=keys[(fam,s,mode,'coverage','jump')];values=dict(test=rmse(ye,B@c),grid_rmse=rmse(yg,Bg@c),grid_max_abs=float(np.max(abs(Bg@c-yg))),max_abs_error=float(np.max(abs(B@c-ye))),train=rmse(yt,A@c),val=rmse(yv,Av@c))
            delta=max(abs(v-rec[k]) for k,v in values.items());assert delta<1e-10
            J=la.block_diag(*(jump(i) for i in pair));M=np.vstack([A,np.sqrt(512*1e-9)*np.eye(24),np.sqrt(512*r['weight'])*J]);cs=la.lstsq(M,np.r_[yt,np.zeros(24+len(J))],lapack_driver='gelsd')[0];sd=float(max(abs(B@(cs-c))));assert sd<1e-9
            maxz=float(max(abs(v).max() for v in zs));assert maxz<=.99+1e-10
            checks.append(dict(regime=fam,seed=s,mode=mode,max_metric_delta=delta,svd_prediction_delta=sd,max_hidden_abs=maxz))
        for p in sorted(d.glob('*.json')):hashes.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}')
        p=root/f'run_{s}.log';hashes.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}')
        print('independent replay',fam,s,flush=True)
    assert len(metrics)==65*n and len(selected)==5*n
    fields=list(dict.fromkeys(k for r in metrics for k in r))
    with (out/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(metrics)
    (out/'primary_selected.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in selected))
    write(out/'manifest.json',manifest);write(out/'primary_summary.json',summary);write(out/'costs.json',costs);write(out/'actual_unique_fit_counts.json',fit_status)
    write(out/'audit_summary.json',dict(base={k:v for k,v in base.items() if k not in ('summary','audit')},coverage={k:v for k,v in cov.items() if k not in ('summary','records')},numpy_replay=dict(states=len(checks),max_metric_delta=max(r['max_metric_delta'] for r in checks),max_svd_prediction_delta=max(r['svd_prediction_delta'] for r in checks),max_hidden_abs=max(r['max_hidden_abs'] for r in checks),checks=checks)))
    (out/'raw_sha256.txt').write_text('\n'.join(hashes)+'\n');print('exported',len(metrics),'metrics,',len(selected),'states')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);export(a.runs,a.out)
