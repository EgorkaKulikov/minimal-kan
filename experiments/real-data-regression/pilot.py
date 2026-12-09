"""Exploratory grouped regression pilot. Never use its scores for confirmation.
Run with one-thread BLAS; see PROTOCOL_PILOT.md. No test evaluation until seal.
"""
import argparse, hashlib, itertools, json, sys, time, traceback
from pathlib import Path
import numpy as np
import scipy.linalg as la
import torch
from sklearn.neural_network import MLPRegressor
from catboost import CatBoostRegressor
from varpro import Geometry, Problem, SPECS, rmse


def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def sorted_rows(a):
    return a[np.lexsort(tuple(a[:,j] for j in range(a.shape[1]-1,-1,-1)))]


def load(path,indices=None):
    if indices is None:
        return [sorted_rows(np.loadtxt(path/(s+'.csv'),delimiter=',')) for s in ('train','validation','test')]
    a=np.genfromtxt(path,delimiter=','); a=a[np.isfinite(a).all(1)]
    ix=json.loads(indices.read_text())['indices']
    return [sorted_rows(a[ix[s]]) for s in ('train','validation','test')]


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--indices',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=5);p.add_argument('--max-nfev',type=int,default=20);p.add_argument('--seed',type=int,default=620002);p.add_argument('--resume',action='store_true');p.add_argument('--stop-after-arm',action='store_true');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=a.resume);torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    tr,va,te=load(a.data,a.indices);d=tr.shape[1]-1;m=2
    # Data partition must be made independently of outcomes. Test is not passed to training.
    lo=tr[:,:d].min(0);hi=tr[:,:d].max(0); span=np.where(hi>lo,hi-lo,1.); mean=tr[:,d].mean();sd=tr[:,d].std();assert sd>0
    def transform(x):return np.where(hi>lo,2*(x-lo)/span-1,0.)
    xt,xv=transform(tr[:,:d]),transform(va[:,:d]);yt,yv=(tr[:,d]-mean)/sd,(va[:,d]-mean)/sd
    xtc,xvc=np.clip(xt,-1,1),np.clip(xv,-1,1)
    trig=('T0.5','T1','T2','T3','T4');g=Geometry(d,m,a.n,tuple(dict.fromkeys(SPECS+trig)))
    H=d*m; budget=25+4*H; bspaces=('B',)*H; rng=np.random.default_rng(a.seed)
    directions=[rng.normal(size=(m,d)) for _ in range(budget)]
    # Identical candidate cap for KAN arms; actual calls/time differ. No time-match claim.
    protocol=dict(phase='exploratory',n=a.n,d=d,m=m,seed=a.seed,max_nfev=a.max_nfev,nonlinear_fit_cap=budget,stored=g.k+g.o,gauge_dimension=g.k+g.o-m*d+1,counts=[len(tr),len(va),len(te)],train_min=lo.tolist(),train_max=hi.tolist(),train_y_mean=mean,train_y_sd=sd,dict=list(SPECS),trig_grid=list(trig),note='Discrete trig grid, not continuous Tri-KAN. All model selection uses train/validation only. Test previously seen only in exploratory additive study, so never confirmation.')
    if a.resume:
        assert json.loads((a.out/'protocol.json').read_text())==protocol, 'protocol changed on resume'
    else:dump(a.out/'protocol.json',protocol)
    states={};trace={};regtrace={};failures=[];times={}; baseline=[];models={}
    if a.resume:
        trace=json.loads((a.out/'candidates.json').read_text());regtrace=json.loads((a.out/'regularization.json').read_text());failures=json.loads((a.out/'failures.json').read_text())
        times=json.loads((a.out/'times.json').read_text())
        assert all(len(rr)==budget for rr in trace.values()) and set(trace)==set(times)
        for name,rr in trace.items():
            valid=[r for r in rr if r.get('status')!='exception']
            if valid:
                best=min(valid,key=lambda r:r['val']);chosen=min((r for r in regtrace[name] if r['kind']=='jump'),key=lambda r:r['val'])
                states[name]=dict(best,**{k:chosen[k] for k in ('c','val','train','weight','kind')})
    def execute(name,plans):
        start=time.perf_counter();records=[];best=None
        def fit(sp,pair,raw,label):
            nonlocal best
            idx=len(records)
            try:
                pr=Problem(g,xtc,yt,xvc,yv,sp,pair); r=pr.fit(raw,a.max_nfev);r.update(label=label,fit=idx)
                if best is None or r['val']<best['val']:best=r
            except Exception as exc:
                r=dict(label=label,fit=idx,spaces=list(sp),pair=list(pair),status='exception',error=repr(exc),traceback=traceback.format_exc());failures.append(dict(arm=name,**r))
            records.append(r)
            return r
        if plans=='global':
            for j in range(budget):
                s=SPECS[j%5];sp=(s,)*H;pair=(s,)*m;fit(sp,pair,g.init(sp,directions[j]),'global_start')
        elif plans=='b2':
            for j in range(budget):fit(bspaces,('B',)*m,g.init(bspaces,directions[j]),'b2_start')
        elif plans=='layer':
            pairs=list(itertools.product(SPECS,repeat=2))
            for j in range(budget):
                s,t=pairs[j%25];sp=(s,)*H;fit(sp,(t,)*m,g.init(sp,directions[j]),'layer_start')
        elif plans in ('independent','restart','trig_grid'):
            dictionary=trig if plans=='trig_grid' else SPECS
            initsp=('T2',)*H if plans=='trig_grid' else bspaces
            for j,pair in enumerate(itertools.product(dictionary,repeat=m)):
                # Match all 25 starts across independent and restart arms.
                fit(initsp,pair,g.init(initsp,directions[j]),'output_pair')
            if best is not None:
                for e in range(H):
                    incumbent=best
                    for k,s in enumerate(s for s in dictionary if s!=incumbent['spaces'][e]):
                        if plans=='restart':
                            sp=incumbent['spaces'];raw=g.U.T@np.asarray(incumbent['h'])+(.005,.015,.03,.06)[k]*np.random.default_rng(a.seed+100+4*e+k).normal(size=g.U.shape[1])
                        else:
                            sp=list(incumbent['spaces']);sp[e]=s;raw=g.switch(incumbent,sp)
                        fit(sp,incumbent['pair'],raw,f'edge_{e}_{k}')
            else:
                for j in range(25,budget):fit(initsp,(dictionary[0],)*m,g.init(initsp,directions[j]),'fallback_start')
        assert len(records)==budget,(name,len(records),budget)
        trace[name]=records
        if best is not None:
            pr=Problem(g,xtc,yt,xvc,yv,best['spaces'],best['pair']); reg=pr.refit(best);regtrace[name]=reg
            # Preserve both penalty paths. Primary pilot arm uses jump, selected on validation.
            chosen=min((r for r in reg if r['kind']=='jump'),key=lambda r:r['val'])
            states[name]=dict(best,**{k:chosen[k] for k in ('c','val','train','weight','kind')})
        times[name]=time.perf_counter()-start
        dump(a.out/'candidates.json',trace);dump(a.out/'regularization.json',regtrace);dump(a.out/'failures.json',failures);dump(a.out/'times.json',times)
        print(name,'seconds',times[name],'val',states.get(name,{}).get('val'),flush=True)
    for name in ('b2','global','layer','independent','restart','trig_grid'):
        if name not in trace:
            execute(name,name)
            if a.stop_after_arm:return
    # Standard tabular baselines. Standardize only on train, no boundary clipping.
    xm=tr[:,:d].mean(0);xs=np.where(tr[:,:d].std(0)>0,tr[:,:d].std(0),1.)
    xts,xvs=(tr[:,:d]-xm)/xs,(va[:,:d]-xm)/xs
    for name in ('mlp','catboost'):
        started=time.perf_counter(); best=None
        configs=list(itertools.product((16,32,64),(1e-4,1e-2),(0,1))) if name=='mlp' else list(itertools.product((4,6,8),(.03,.1),(300,800)))
        for j,(v1,v2,v3) in enumerate(configs):
            begin=time.perf_counter()
            try:
                if name=='mlp':
                    model=MLPRegressor(hidden_layer_sizes=(v1,v1),activation='tanh',solver='lbfgs',alpha=v2,max_iter=500,max_fun=10000,random_state=a.seed+v3);model.fit(xts,yt)
                else:
                    model=CatBoostRegressor(depth=v1,learning_rate=v2,iterations=v3,random_seed=a.seed,thread_count=1,verbose=False,allow_writing_files=False);model.fit(xts,yt,eval_set=(xvs,yv),use_best_model=True)
                score=rmse(yv,model.predict(xvs)); r=dict(arm=name,config=[v1,v2,v3],val=score,seconds=time.perf_counter()-begin,status='ok')
                if name=='mlp':r['iterations']=int(model.n_iter_);r['parameters']=sum(x.size for x in model.coefs_+model.intercepts_)
                else:r['trees']=int(model.tree_count_)
                if best is None or score<best['val']:best=r;models[name]=model
            except Exception as exc:r=dict(arm=name,config=[v1,v2,v3],status='exception',error=repr(exc),seconds=time.perf_counter()-begin)
            baseline.append(r)
        times[name]=time.perf_counter()-started
        if best is not None:
            import pickle
            (a.out/(name+'.pkl')).write_bytes(pickle.dumps(models[name]))
            states[name]=dict(best,model_sha256=hashlib.sha256((a.out/(name+'.pkl')).read_bytes()).hexdigest())
    dump(a.out/'baseline_candidates.json',baseline);dump(a.out/'selected_before_test.json',states)
    seal=hashlib.sha256((a.out/'selected_before_test.json').read_bytes()).hexdigest();(a.out/'selection.sha256').write_text(seal+'\n')
    # Only now transform and evaluate test, with native forward / independent LS audit.
    xe=transform(te[:,:d]);xec=np.clip(xe,-1,1);yes=te[:,d];results=[]
    outside=((xe < -1-1e-12)|(xe>1+1e-12)).any(1)
    def metrics(y,p):return dict(rmse=rmse(y,p),mae=float(np.abs(y-p).mean()),r2=float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)))
    for name,state in states.items():
        extra={}
        if name in models:pred=models[name].predict((te[:,:d]-xm)/xs)*sd+mean
        else:
            yn,z=g.predict(xec,state); native=g.native(xec,state);delta=float(max(abs(yn-native)));assert delta<1e-10
            pr=Problem(g,xtc,yt,xvc,yv,state['spaces'],state['pair']);B=g.outmat(g.hidden(pr.D,np.asarray(state['h'])),state['pair']);J=la.block_diag(*(g.jumps[s] for s in state['pair']))
            AA=np.vstack([B,pr.Rg,np.sqrt(len(yt)*state['weight'])*J]);YY=np.r_[pr.Y,np.zeros(len(J))];Q,R=la.qr(AA,mode='economic');c=la.solve_triangular(R,Q.T@YY);sdelt=float(np.max(np.abs(g.outmat(z,state['pair'])@(c-np.asarray(state['c'])))));assert sdelt<1e-8
            zt=g.hidden(pr.D,np.asarray(state['h']));hout=((z<zt.min(0))|(z>zt.max(0))).any(1)
            rec=trace[name];extra=dict(native_delta=delta,independent_qr_delta=sdelt,hidden_outside=int(hout.sum()),hidden_bound=g.bound(state['h']),fits=len(rec),nfev=sum(r.get('nfev',0) for r in rec),calls=sum(r.get('calls',0) for r in rec),cap_stops=sum(r.get('status')==0 for r in rec),failures=sum(r.get('status')=='exception' for r in rec),stored=g.k+g.o,spaces=state['spaces'],pair=state['pair'],weight=state['weight'])
            pred=yn*sd+mean
        r=dict(arm=name,**metrics(yes,pred),val_rmse=state['val']*sd,seconds=times[name],outside_rows=int(outside.sum()),outside_rmse=rmse(yes[outside],pred[outside]) if outside.any() else None,inside_rmse=rmse(yes[~outside],pred[~outside]) if (~outside).any() else None,**extra)
        results.append(r)
    dump(a.out/'results.json',dict(protocol=protocol,seal=seal,results=results));print(json.dumps(results,indent=2),flush=True)

if __name__=='__main__':main()
