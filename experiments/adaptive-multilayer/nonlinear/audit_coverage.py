"""Independent SVD reconstruction of all coverage scores and grid/test results."""
import argparse, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
import scipy.linalg as la
import torch
from run import points,target,N,W,P,SPECS,RIDGE
from tail_regularizer import WEIGHTS,KINDS,jump_matrix,matrix_for,augmented
from coverage import PROBE_N

def read(p): return json.loads(p.read_text())
def stats(v): return {k:float(f(v)) for k,f in [('median',np.median),('q1',lambda x:np.quantile(x,.25)),('q3',lambda x:np.quantile(x,.75)),('max',np.max)]}
def paired(v,b): return dict(wins=int(np.sum(v<b-1e-13)),ties=int(np.sum(abs(v-b)<=1e-13)),losses=int(np.sum(v>b+1e-13)),paired_median_reduction_pct=float(100*np.median(1-v/b)))
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--partial',action='store_true');a=p.parse_args();sys.path.insert(0,str(a.repo/'src'));torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    from minimal_kan.basis import Poly,LocalTrig,LocalHyp,MinimalSplineBasis
    def gen(i):
        fam,s=SPECS[i];return {'B':lambda:Poly(),'T':lambda:LocalTrig(s),'H':lambda:LocalHyp(s)}[fam]()
    bs=[MinimalSplineBasis.uniform(N,-1.,1.,gen(i)) for i in range(5)];jumps=[jump_matrix(b) for b in bs]
    def ev(i,t):return bs[i].dense(torch.from_numpy(np.ascontiguousarray(t))).numpy()
    def mesh(t):return np.stack(np.meshgrid(t,t,indexing='ij'),axis=-1).reshape(-1,2)
    xp=mesh((np.arange(PROBE_N)*2+1)/PROBE_N-1);xg=mesh(np.linspace(-1,1,201));Dg=[[ev(i,xg[:,p]) for p in range(2)] for i in range(5)]
    planned=[(r,int(s)) for r,s in (l.split() for l in (a.runs/'jobs.txt').read_text().splitlines())];assert len(planned)==20 and len(set(s+d for _,s in planned for d in (0,100,200)))==60
    max_q=0.;max_score=0.;max_pred=0.;max_test=0.;max_native=0.;max_ls=0.;count=0;selected=0;records=[];missing=[]
    for regime,seed in planned:
        d=a.runs/f'run_{seed}'
        if not (d/'coverage_results.json').exists() or not (d/'results.json').exists():missing.append(seed);continue
        r=read(d/'coverage_before_test.json');base=read(d/'selected_before_test.json');val=read(d/'regularization_before_test.json');rr=read(d/'coverage_results.json');vr=read(d/'regularization_results.json')
        xt,xv,xe=[points(n,seed+off) for n,off in ((512,0),(512,100),(4096,200))];yt,yv,ye,yg=[target(x,regime) for x in (xt,xv,xe,xg)]
        for mode,s in base.items():
            h=np.array(s['h']).reshape(2,2,W);sp=s['spaces'];pair=s['pair']
            def z(x):return np.column_stack([sum(ev(sp[2*q+j],x[:,j])@h[q,j] for j in range(2)) for q in range(2)])
            zt,zv,zp,ze=[z(x) for x in (xt,xv,xp,xe)];zg=np.column_stack([sum(Dg[sp[2*q+j]][j]@h[q,j] for j in range(2)) for q in range(2)]);assert max(np.max(abs(z)) for z in (zt,zv,zp,ze,zg))<=.99+1e-10
            A,Av,Ap,B,Bg=[np.column_stack([ev(i,z[:,q]) for q,i in enumerate(pair)]) for z in (zt,zv,zp,ze,zg)]
            def group(z):return ((z[:,0]<zt[:,0].min())|(z[:,0]>zt[:,0].max())).astype(int)+2*((z[:,1]<zt[:,1].min())|(z[:,1]>zt[:,1].max())).astype(int)
            gv,gp,ge=map(group,(zv,zp,ze));sig2=float(np.sum((A@np.array(s['c'])-yt)**2)/(len(yt)-P));meta=r['metadata'][mode];assert abs(meta['sigma2']-sig2)<1e-14 and meta['validation_counts']==np.bincount(gv,minlength=4).tolist() and meta['probe_counts']==np.bincount(gp,minlength=4).tolist()
            for kind in KINDS:
                rows=r['trace'][mode][kind];assert [x['weight'] for x in rows]==list(WEIGHTS);scores=[]
                for row,old in zip(rows,val['trace'][mode][kind]):
                    assert all(row[k]==old[k] for k in ('weight','c','val','train'))
                    M,Y=augmented(A,yt,RIDGE,matrix_for(pair,jumps,kind),row['weight']);u,ss,vt=la.svd(M,full_matrices=False);factor=vt.T/ss;sol=factor@(u.T@Y);c=np.array(row['c']);pd=float(np.max(abs(B@(sol-c))));assert pd<1e-9;max_pred=max(max_pred,pd)
                    qv,qp=[np.bincount(g,weights=np.sum((D@factor)**2,axis=1),minlength=4)/len(D) for D,g in ((Av,gv),(Ap,gp))]
                    qd=max(float(np.max(abs(qv-row['q_validation']))),float(np.max(abs(qp-row['q_probe']))));max_q=max(max_q,qd);assert np.allclose(qv,row['q_validation'],atol=1e-8,rtol=1e-7) and np.allclose(qp,row['q_probe'],atol=1e-8,rtol=1e-7)
                    score=float(np.mean((Av@c-yv)**2)+sig2*np.maximum(qp-qv,0).sum());sd=abs(score-row['score']);max_score=max(max_score,sd);assert np.isclose(score,row['score'],atol=1e-12,rtol=1e-7);scores.append(score);count+=1
                assert min(rows,key=lambda x:x['score'])==r['selected'][mode][kind];assert rows[int(np.argmin(scores))]['weight']==r['selected'][mode][kind]['weight']
            for rule,kind in [('base','base'),('validation','ridge'),('validation','jump'),('coverage','ridge'),('coverage','jump')]:
                state=s if rule=='base' else (val if rule=='validation' else r)['selected'][mode][kind];src=rr if rule=='coverage' else vr;row=next(x for x in src['rows'] if x['mode']==mode and x['kind']==kind);c=np.array(state['c']);e=(B@c-ye)**2;g=(Bg@c-yg)**2;td=abs(np.sqrt(e.mean())-row['test']);max_test=max(max_test,float(td));assert td<1e-11 and row['clip']==0 and row['outside_count']==int(np.count_nonzero(ge));assert abs(e[ge!=0].sum()-row['outside_squared_error'])<1e-8 and abs(e.sum()-row['total_squared_error'])<1e-8
                if rule=='coverage':selected+=1;max_native=max(max_native,row['native_delta']);max_ls=max(max_ls,row['independent_ls_delta'])
                records.append(dict(regime=regime,seed=seed,rule=rule,kind=kind,**{k:v for k,v in row.items() if k!='kind'},grid_rmse=float(np.sqrt(g.mean())),grid_max_abs=float(np.sqrt(g.max()))))
        print('verified',seed,flush=True)
    if missing and not a.partial:raise RuntimeError(f'incomplete {missing}')
    summary={}
    for regime in ('matched','detuned'):
        rows=[r for r in records if r['regime']==regime];seeds=sorted(set(r['seed'] for r in rows));summary[regime]={};
        if not seeds:continue
        modes=sorted(set(r['mode'] for r in rows));keys=['base_base','validation_ridge','validation_jump','coverage_ridge','coverage_jump'];series={}
        for mode in modes:
            summary[regime][mode]={};series[mode]={}
            for key in keys:
                rule,kind=key.split('_');rs=sorted([r for r in rows if r['mode']==mode and r['rule']==rule and r['kind']==kind],key=lambda r:r['seed']);v=np.array([r['test'] for r in rs]);series[mode][key]=v
                summary[regime][mode][key]=dict(**stats(v),grid=stats([r['grid_rmse'] for r in rs]),grid_max_abs=float(max(r['grid_max_abs'] for r in rs)),weights=dict(Counter(str(r['weight']) for r in rs)),outside_SSE_total=float(sum(r['outside_squared_error'] for r in rs)),total_SSE=float(sum(r['total_squared_error'] for r in rs)),worst_seed=int(rs[int(np.argmax(v))]['seed']))
            for kind in KINDS:summary[regime][mode]['coverage_vs_validation_'+kind]=paired(series[mode]['coverage_'+kind],series[mode]['validation_'+kind])
        for key in keys:
            summary[regime]['adaptive_all_vs_controls_'+key]={mode:paired(series['adaptive_all'][key],series[mode][key]) for mode in modes if mode!='adaptive_all'}
    a.out.write_text(json.dumps(dict(complete=not missing,missing=missing,score_candidates_checked=count,coverage_states_checked=selected,max_q_delta=max_q,max_score_delta=max_score,max_svd_prediction_delta=max_pred,max_test_delta=max_test,max_native_delta=max_native,max_independent_ls_delta=max_ls,summary=summary,records=records),indent=2,allow_nan=False)+'\n')
    for regime in summary:
        if 'adaptive_all' in summary[regime]:print(regime,json.dumps(summary[regime]['adaptive_all'],indent=2),flush=True)
if __name__=='__main__':main()
