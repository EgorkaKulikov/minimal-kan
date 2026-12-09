"""Export complete audited transfer series; no selection or optimization."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import scipy.linalg as la
import torch
from transfer_targets import target,jobs
from transfer import PRIMARY, summarize, costs

N=10;W=12;H=.2;knots=np.linspace(-1,1,N+1);names=['B','T2','T4','H1','H3']
specs=[('B',0.),('T',2.),('T',4.),('H',1.),('H',3.)]

def outer(i,u,d):
    fam,w=specs[i]
    if fam=='B':return (u*u/(2*H*H),u/(H*H),np.full_like(u,1/(H*H)))[d]
    if fam=='T':
        den=2*np.sin(w*H/2)**2
        return (np.sin(w*u/2)**2/den,w*np.sin(w*u)/(2*den),w*w*np.cos(w*u)/(2*den))[d]
    den=2*np.sinh(w*H/2)**2
    return (np.sinh(w*u/2)**2/den,w*np.sinh(w*u)/(2*den),w*w*np.cosh(w*u)/(2*den))[d]

def basis(i,t,d=0,k=None):
    t=np.asarray(t);k=np.searchsorted(knots[1:-1],t,side='right') if k is None else np.asarray(k)
    left=outer(i,knots[k+1]-t,d)*(-1)**d;right=outer(i,t-knots[k],d)
    A=np.zeros((len(t),W));A[np.arange(len(t))[:,None],k[:,None]+np.arange(3)]=np.column_stack((left,(1. if d==0 else 0.)-left-right,right));return A

def jump(i):
    k=np.arange(1,N);return H*H*(basis(i,knots[1:-1],2,k)-basis(i,knots[1:-1],2,k-1))

def points(n,s):return (2*torch.rand(n,2,generator=torch.Generator().manual_seed(s),dtype=torch.float64)-1).numpy()
def mesh(t):return np.stack(np.meshgrid(t,t,indexing='ij'),axis=-1).reshape(-1,2)
def rmse(y,z):return float(np.sqrt(np.mean((y-z)**2)))
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def export(root,out):
    root=root.resolve();out.mkdir(parents=True,exist_ok=False)
    manifest=read(root/'manifest.json');series=manifest['series'];plan=jobs(series)
    assert read(root/'complete.json')==dict(passed=True,series=series,splits=len(plan))
    assert [(s,int(n)) for s,n in (l.split() for l in (root/'jobs.txt').read_text().splitlines())]==plan
    base,cov=map(read,(root/'base_audit.json',root/'coverage_audit.json'))
    assert base['complete'] and cov['complete']
    assert base['candidate_count']==193*len(plan) and base['screen_count']==250*len(plan)
    assert cov['score_candidates_checked']==176*len(plan) and len(cov['records'])==55*len(plan)
    records=cov['records'];keys={(r['regime'],r['seed'],r['mode'],r['rule'],r['kind']):r for r in records};assert len(keys)==len(records)
    assert all(r['clip']==0 for r in records)
    assert summarize(records,plan)==read(root/'primary_summary.json')
    assert costs(root,plan)==read(root/'costs.json')
    xg=mesh(np.linspace(-1,1,201));metrics=[];selected=[];checks=[];hashes=[];fit_status=[]
    for fam,s in plan:
        d=root/f'run_{s}';sel=read(d/'selected_before_test.json');cv=read(d/'coverage_before_test.json')['selected'];raw=read(d/'candidates_before_test.json')
        assert len(sel)==11 and sum(map(len,raw.values()))==193
        for mode,r in sel.items():
            for rec in records:
                if rec['regime']==fam and rec['seed']==s and rec['mode']==mode:
                    metrics.append(dict(rec,hidden_spaces='/'.join(names[i] for i in r['spaces']),output_spaces='/'.join(names[i] for i in r['pair'])))
        fits=[r for v in raw.values() for r in v];fit_status.append(dict(regime=fam,seed=s,nfev=sum(r['nfev'] for r in fits),calls=sum(r['calls'] for r in fits),njev=sum(r['njev'] for r in fits),jcalls=sum(r['jcalls'] for r in fits),cap_terminations=sum(r['termination']==0 for r in fits),total_fits=len(fits)))
        xt,xv,xe=[points(n,s+offset) for n,offset in ((512,0),(512,100),(4096,200))]
        yt,yv,ye,yg=[target(x,fam) for x in (xt,xv,xe,xg)]
        for mode in PRIMARY:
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
    fields=list(dict.fromkeys(k for r in metrics for k in r))
    with (out/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(metrics)
    (out/'primary_selected.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n' for r in selected))
    write(out/'manifest.json',manifest);write(out/'primary_summary.json',read(root/'primary_summary.json'));write(out/'costs.json',read(root/'costs.json'));write(out/'actual_unique_fit_counts.json',fit_status)
    write(out/'audit_summary.json',dict(base={k:v for k,v in base.items() if k not in ('summary','audit')},coverage={k:v for k,v in cov.items() if k not in ('summary','records')},numpy_replay=dict(states=len(checks),max_metric_delta=max(r['max_metric_delta'] for r in checks),max_svd_prediction_delta=max(r['svd_prediction_delta'] for r in checks),max_hidden_abs=max(r['max_hidden_abs'] for r in checks),checks=checks)))
    (out/'raw_sha256.txt').write_text('\n'.join(hashes)+'\n');print('exported',len(metrics),'metrics,',len(selected),'states')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);export(a.runs,a.out)
