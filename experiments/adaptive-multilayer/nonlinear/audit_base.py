"""Independently replay candidate selection and test predictions; no model selection on test."""
import argparse, json, hashlib, sys
from pathlib import Path
from collections import Counter
from itertools import product
import numpy as np
import scipy.linalg as la
import torch
from run import points, target, N, W, P, LIMIT, RIDGE, SPECS, NAMES

MODES=['B2','common','common_budget','independent','adaptive_all','fixed_hidden_budget','adaptive_common_output']
STAGE=['adaptive_all','fixed_hidden_budget','adaptive_common_output']
STAGE3=['alternating_all','frozen_output_budget','alternating_fixed_hidden','alternating_common_output']
MODES+=STAGE3

def read(p): return json.loads(p.read_text())
def dump(p,d): p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def rmse(y,p):return float(np.sqrt(np.mean((y-p)**2)))
def main():
    a=argparse.ArgumentParser();a.add_argument('--repo',required=True,type=Path);a.add_argument('--runs',required=True,type=Path);a.add_argument('--out',required=True,type=Path);a.add_argument('--allow-partial',action='store_true');a=a.parse_args()
    sys.path.insert(0,str(a.repo/'src'))
    from minimal_kan.basis import Poly, LocalTrig, LocalHyp, MinimalSplineBasis
    from minimal_kan.nn import KAN, EdgeSpec
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    def gen(i):
        fam,s=SPECS[i];return {'B':lambda:Poly(),'T':lambda:LocalTrig(s),'H':lambda:LocalHyp(s)}[fam]()
    bases=[MinimalSplineBasis.uniform(N,-1.,1.,gen(i)) for i in range(5)]
    def ev(i,t):return bases[i].dense(torch.from_numpy(np.ascontiguousarray(t))).numpy()
    # Rebuild selection, evaluate selected states via the native KAN and SVD.
    planned=[(r,int(s)) for r,s in (l.split() for l in (a.runs/'jobs.txt').read_text().splitlines())]
    assert len(planned)==20 and len(set(s+off for _,s in planned for off in (0,100,200)))==60
    results=[]; audits=[]; candidate_count=0; screen_count=0; max_screen_delta=0.; missing=[]
    for regime,seed in planned:
        p=a.runs/f'run_{seed}'
        if not (p/'results.json').is_file():
            missing.append(seed);continue
        proto=read(p/'protocol.json'); cands=read(p/'candidates_before_test.json');sel=read(p/'selected_before_test.json');res=read(p/'results.json')
        assert proto['target']==regime and res['regime']==regime and res['seed']==seed
        pairs=cands['pairs'];extra=cands['common_restarts'];assert len(pairs)==25 and len(extra)==20
        common=[r for r in pairs if r['pair'][0]==r['pair'][1]]
        derived={'B2':min([r for r in common+extra if r['pair']==[0,0]],key=lambda r:r['val']), 'common':min(common,key=lambda r:r['val']), 'common_budget':min(common+extra,key=lambda r:r['val']), 'independent':min(pairs,key=lambda r:r['val'])}
        snapshots={}
        for mode in STAGE:
            trace=cands[mode];assert len(trace)==16
            inc=derived['common_budget'] if mode=='adaptive_common_output' else derived['independent']
            snaps=[inc]
            for i in range(4):
                group=trace[i*4:i*4+4]
                assert all(r['pair']==inc['pair'] for r in group)
                if mode=='fixed_hidden_budget': assert all(r['spaces']==[0]*4 for r in group)
                else:
                    assert all([j for j,(x,y) in enumerate(zip(r['spaces'],inc['spaces'])) if x!=y]==[i] for r in group)
                    assert len(set(r['spaces'][i] for r in group))==4
                inc=min([inc]+group,key=lambda r:r['val']);snaps.append(inc)
            derived[mode]=inc;snapshots[mode]=snaps
        xt,xv,xe=[points(n,seed+d) for n,d in [(512,0),(512,100),(4096,200)]]
        yt,yv,ye=[target(x,regime) for x in (xt,xv,xe)]
        D=[[ [ev(i,x[:,j]) for j in range(2)] for i in range(5)] for x in (xt,xv)]
        def hidden(designs,r):
            h=np.array(r['h']).reshape(2,2,W);s=r['spaces'];return np.column_stack([sum(designs[s[2*q+j]][j]@h[q,j] for j in range(2)) for q in range(2)])
        def outmat(z,pair):return np.column_stack([ev(i,z[:,q]) for q,i in enumerate(pair)])
        screens=read(p/'screen_before_test.json')
        for mode,source,kind in [('alternating_all','adaptive_all','independent'),('frozen_output_budget','adaptive_all','frozen'),('alternating_fixed_hidden','fixed_hidden_budget','independent'),('alternating_common_output','adaptive_common_output','common')]:
            ss=snapshots[source];rr=cands[mode];sc=screens[mode];assert len(rr)==25
            if kind=='independent':
                assert len(sc)==125
                for idx,pair in enumerate(product(range(5),repeat=2)):
                    group=sc[5*idx:5*idx+5];assert all(x['pair']==list(pair) and x['snapshot']==j for j,x in enumerate(group))
                    rebuilt=[]
                    for x,state in zip(group,ss):
                        A=outmat(hidden(D[0],state),pair);Av=outmat(hidden(D[1],state),pair)
                        M=np.vstack([A,np.sqrt(512*RIDGE)*np.eye(P)])
                        c=la.lstsq(M,np.r_[yt,np.zeros(P)],lapack_driver='gelsd')[0]
                        v=rmse(yv,Av@c);delta=abs(v-x['val']);assert delta<1e-10
                        max_screen_delta=max(max_screen_delta,delta);screen_count+=1;rebuilt.append(v)
                    j=min(group,key=lambda x:x['val'])['snapshot'];assert group[j]['val']<=min(rebuilt)+1e-10
                    assert rr[idx]['pair']==list(pair) and rr[idx]['spaces']==ss[j]['spaces'] and rr[idx]['start']==f'revisit_{pair[0]}_{pair[1]}_s{j}'
            elif kind=='common':
                assert not sc
                for i,j in product(range(5),repeat=2):
                    r=rr[i*5+j];assert r['pair']==[i,i] and r['spaces']==ss[j]['spaces'] and r['start']==f'revisit_{i}_{i}_s{j}'
            else:
                assert not sc
                for j,k in product(range(5),repeat=2):
                    r=rr[j*5+k];assert r['pair']==ss[j]['pair'] and r['spaces']==ss[j]['spaces'] and r['start']==f'revisit_frozen_s{j}_p{k}'
            derived[mode]=min([ss[-1]]+rr,key=lambda r:r['val'])
        assert all(derived[k]==sel[k] for k in MODES)
        maxval=0.;maxtrain=0.;maxjac=0.;boundmax=0.;minbasis=0.
        for r in pairs+extra+sum([cands[k] for k in STAGE+STAGE3],[]):
            candidate_count+=1
            h=np.array(r['h']).reshape(2,2,W);c=np.array(r['c']);pair=r['pair'];z=hidden(D[0],r);zv=hidden(D[1],r)
            bound=float(np.maximum(-h.min(2).sum(1),h.max(2).sum(1)).max());boundmax=max(boundmax,bound)
            assert bound<=LIMIT+1e-10 and max(abs(z).max(),abs(zv).max())<=LIMIT+1e-10
            assert np.max(np.abs(h[:,0,:].sum(1)-h[:,1,:].sum(1)))<1e-9
            maxval=max(maxval,abs(r['val']-rmse(yv,outmat(zv,pair)@c)))
            maxtrain=max(maxtrain,abs(r['train']-rmse(yt,outmat(z,pair)@c)))
            if r['jac_error'] is not None: maxjac=max(maxjac,r['jac_error'])
        assert maxval<1e-11 and maxtrain<1e-11
        for row in res['rows']:
            mode=row['mode'];r=sel[mode];h=np.array(r['h']).reshape(4,W);c=np.array(r['c']);pair=r['pair'];spaces=r['spaces']
            net=KAN([2,2,1],[[[EdgeSpec(gen(spaces[2*q+j]),n=N,a=-1.,b=1.) for j in range(2)] for q in range(2)],[EdgeSpec(gen(i),n=N,a=-1.,b=1.) for i in pair]],base=None,share_basis=False)
            with torch.no_grad():
                for q in range(2):
                    for j in range(2):
                        g,k=net.layers[0].edge_slot(q,j);net.layers[0].params[g][k].copy_(torch.from_numpy(h[2*q+j]))
                for j in range(2):
                    g,k=net.layers[1].edge_slot(0,j);net.layers[1].params[g][k].copy_(torch.from_numpy(c[j*W:(j+1)*W]))
                z=net.layers[0](torch.from_numpy(xe)).numpy();pred=net(torch.from_numpy(xe)).numpy().ravel()
            assert net.n_trainable()==72
            delta=abs(rmse(ye,pred)-row['test']);assert delta<1e-11
            A=np.vstack((outmat(hidden(D[0],r),pair),np.sqrt(512*RIDGE)*np.eye(P)));cs=la.lstsq(A,np.r_[yt,np.zeros(P)],lapack_driver='gelsd')[0]
            svd=float(np.max(np.abs(outmat(z,pair)@(cs-c))));assert svd<1e-10
            assert abs(z).max()<=LIMIT+1e-10 and row['clip']==0
            assert row['hidden_spaces']==[NAMES[i] for i in spaces] and row['spaces']==[NAMES[i] for i in pair]
            audits.append(dict(seed=seed,regime=regime,mode=mode,test_rmse_delta=delta,svd_prediction_delta=svd,max_candidate_validation_rmse_delta=maxval,max_candidate_training_rmse_delta=maxtrain,max_jac_error=maxjac,max_candidate_bound=boundmax))
        results.append(res)
    if missing and not a.allow_partial:raise RuntimeError(f'incomplete seeds {missing}')
    summary={}
    for regime in ('matched','detuned'):
        rr=[r for r in results if r['regime']==regime]
        if not rr:continue
        by={m:np.array([next(x['test'] for x in r['rows'] if x['mode']==m) for r in rr]) for m in MODES}
        z=by['adaptive_all'];st={m:dict(median=float(np.median(x)),q1=float(np.quantile(x,.25)),q3=float(np.quantile(x,.75)),adaptive_wins=int(np.sum(z<x)),adaptive_ties=int(np.sum(z==x)),adaptive_paired_median_reduction_pct=float(100*np.median(1-z/x))) for m,x in by.items()}
        st['independent_vs_common_budget']={'wins':int(np.sum(by['independent']<by['common_budget'])),'paired_median_reduction_pct':float(100*np.median(1-by['independent']/by['common_budget']))}
        spaces=Counter(tuple(x['hidden_spaces']+x['spaces']) for r in rr for x in r['rows'] if x['mode']=='adaptive_all')
        totals={k:int(sum(r[k] for r in rr)) for k in ('independent_nfev','common_budget_nfev')}
        for k in STAGE:totals[k+'_stage2']=int(sum(r['stage2_nfev'][k] for r in rr))
        summary[regime]=dict(seeds=[r['seed'] for r in rr],statistics=st,adaptive_spaces={','.join(k):v for k,v in spaces.items()},nonlinear_nfev=totals,clip_count=sum(x['clip'] for r in rr for x in r['rows']))
    dump(a.out,dict(summary=summary,complete=len(results)==20,missing_seeds=missing,candidate_count=candidate_count,screen_count=screen_count,max_screen_delta=max_screen_delta,selected_count=len(audits),max_test_rmse_delta=max(x['test_rmse_delta'] for x in audits),max_svd_prediction_delta=max(x['svd_prediction_delta'] for x in audits),max_candidate_validation_rmse_delta=max(x['max_candidate_validation_rmse_delta'] for x in audits),max_candidate_training_rmse_delta=max(x['max_candidate_training_rmse_delta'] for x in audits),max_jac_error=max(x['max_jac_error'] for x in audits),audit=audits))
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
