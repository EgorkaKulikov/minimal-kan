import csv,json,sys,time
from pathlib import Path
import numpy as np
import scipy.linalg as la
import torch
from varpro import Geometry, Problem, rmse, SPECS

torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
root=Path(__file__).resolve().parents[1]
ref=root/'adaptive-multilayer/nonlinear/reference'
# Original experiment's generator and target, unchanged.
sys.path.insert(0,str(root/'adaptive-multilayer/nonlinear'))
from run import points,target

out={'reference_replay':[],'directional_jacobian':[],'fits':[]}
g=Geometry(2,2,10)
rows={(int(r['seed']),r['mode']):r for r in csv.DictReader((ref/'results.csv').open()) if r['rule']=='coverage' and r['kind']=='jump'}
for line in (ref/'primary_selected.jsonl').read_text().splitlines():
    r=json.loads(line); seed=r['seed']; regime=r['regime']
    state=dict(r,spaces=[SPECS[s] for s in r['spaces']],pair=[SPECS[s] for s in r['pair']])
    x=points(4096,seed+200); pred,_=g.predict(x,state)
    native=g.native(x,state); err=rmse(target(x,regime),pred); expected=float(rows[seed,r['mode']]['test'])
    out['reference_replay'].append(dict(seed=seed,mode=r['mode'],rmse=err,reference=expected,delta=abs(err-expected),native_delta=float(np.max(np.abs(pred-native)))))
assert len(out['reference_replay'])==80
assert max(r['delta'] for r in out['reference_replay'])<1e-10
assert max(r['native_delta'] for r in out['reference_replay'])<1e-10
for d,m,n in [(2,2,10),(4,2,5),(8,2,10),(4,3,5)]:
    g=Geometry(d,m,n); rng=np.random.default_rng(620001+d+m+n)
    x=rng.uniform(-1,1,(300,d)); y=np.sin(x[:,0])+np.prod(x[:,:2],axis=1)
    sp=[SPECS[i%5] for i in range(d*m)]; pair=[SPECS[(i+2)%5] for i in range(m)]
    pr=Problem(g,x[:200],y[:200],x[200:],y[200:],sp,pair)
    for scale in [.02,.8]:
        raw=scale*rng.normal(size=g.U.shape[1]); dr=rng.normal(size=len(raw));dr/=la.norm(dr)
        eps=1e-6; fd=(pr.fun(raw+eps*dr)-pr.fun(raw-eps*dr))/(2*eps); j=pr.jac(raw)@dr
        delta=float(la.norm(fd-j)/max(1,la.norm(fd))); assert delta<1e-5,(d,m,n,scale,delta)
        pr.calc(raw); h=pr.cache['h']; A=pr.cache['A']; c=pr.cache['c']; svd=la.lstsq(A,pr.Y,lapack_driver='gelsd')[0]
        svd_delta=float(np.max(np.abs(A@(c-svd)))); assert svd_delta<1e-9
        assert g.bound(h)<=.99+1e-12
        out['directional_jacobian'].append(dict(d=d,m=m,n=n,scale=scale,error=delta,svd_delta=svd_delta,bound=g.bound(h)))
    raw=g.init(sp,rng.normal(size=(m,d)))
    r=pr.fit(raw,15); r2=pr.fit(raw,15)
    a,z=g.predict(x,r); b=g.native(x,r); replay=max(abs(np.array(r['h'])-np.array(r2['h'])))
    assert max(abs(a-b))<1e-10 and replay<1e-12 and np.max(np.abs(z))<=.99+1e-12
    out['fits'].append(dict(d=d,m=m,n=n,val=r['val'],native_delta=float(max(abs(a-b))),replay_coef_delta=float(replay),status=r['status'],nfev=r['nfev']))
print(json.dumps(out,indent=2))
