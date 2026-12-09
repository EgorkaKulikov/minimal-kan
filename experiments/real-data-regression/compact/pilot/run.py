import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import scipy.linalg as la
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
import torch
from minimal_kan.basis import Poly, LocalTrig, LocalHyp, ExpRates, MinimalSplineBasis
from minimal_kan.nn import KAN, EdgeSpec

D=('B','T1','T2','H1','H2','EP-','EP+')
T=('T0.2','T0.5','T0.8','T1.1','T1.4','T1.7','T2')
W=(0.,1e-6,1e-4,1e-3,1e-2,.1,1.,10.,100.)
RIDGE=1e-9; SIZES=(2,3,5,10); SEEDS=(720001,720002)
def dump(p,o):p.write_text(json.dumps(o,allow_nan=False,separators=(',',':'))+'\n')
def rmse(y,p):return float(np.sqrt(np.mean((y-p)**2)))
def gen(s):
    if s=='B':return Poly()
    if s.startswith('T'):return LocalTrig(float(s[1:]))
    if s.startswith('H'):return LocalHyp(float(s[1:]))
    if s=='EP-':return ExpRates(-.5,-2.)
    if s=='EP+':return ExpRates(.5,2.)
    raise ValueError(s)
def plans(gr,seed):
    rng=np.random.default_rng(seed);unique=np.unique(gr);sizes={g:sum(gr==g) for g in unique};order=sorted(rng.permutation(unique),key=lambda g:-sizes[g]);bins=[[] for _ in range(5)];counts=np.zeros(5,int)
    for g in order:
        j=int(np.argmin(counts));bins[j].append(g);counts[j]+=sizes[g]
    for j in range(5):
        test=np.isin(gr,bins[j]);rest=np.unique(gr[~test]);v=np.random.default_rng(seed+100+j).permutation(rest)[:round(len(rest)*.25)];val=np.isin(gr,v);tr=~(val|test)
        assert not np.any(val&test);yield np.flatnonzero(tr),np.flatnonzero(val),np.flatnonzero(test)
class Basis:
    def __init__(self,n):
        self.n=n;self.w=n+2;self.b={};self.j={}
        for s in dict.fromkeys(D+T):
            b=MinimalSplineBasis.uniform(n,-1.,1.,gen(s));self.b[s]=b;t=b.x[1:-1];k=torch.arange(1,n);J=((2/n)**2*(b.scatter(k,b.eval_on(t,k,2))-b.scatter(k-1,b.eval_on(t,k-1,2)))).numpy();self.j[s]=J
            t=np.linspace(-1,1,101);A=self.ev(s,t);assert A.min()>-1e-12 and np.max(abs(A.sum(1)-1))<1e-12
            C=la.lstsq(A,b.gen.phi(torch.from_numpy(t)).numpy())[0];assert np.linalg.matrix_rank(J)==n-1 and np.max(abs(J@C))<1e-9
    def ev(self,s,t):return self.b[s].dense(torch.from_numpy(np.ascontiguousarray(t))).numpy()
    def mat(self,x,sp):return np.column_stack([self.ev(s,x[:,j]) for j,s in enumerate(sp)])
    def native(self,x,sp,c):
        net=KAN([x.shape[1],1],[[EdgeSpec(gen(s),n=self.n,a=-1,b=1) for s in sp]],base=None,share_basis=False)
        with torch.no_grad():
            for p,s in enumerate(sp):
                g,j=net.layers[0].edge_slot(0,p);net.layers[0].params[g][j].copy_(torch.from_numpy(c[p*self.w:(p+1)*self.w]))
            y=net(torch.from_numpy(np.ascontiguousarray(x))).numpy().ravel()
        assert net.n_spline_coefficients()==len(c);return y
class Search:
    def __init__(self,b,xt,yt,xv,yv,kind):
        self.b,self.yt,self.yv,self.kind=b,yt,yv,kind;self.d=xt.shape[1];self.p=self.d*b.w;self.n=len(yt);self.T={(j,s):b.ev(s,xt[:,j]) for j in range(self.d) for s in b.b};self.V={(j,s):b.ev(s,xv[:,j]) for j in range(self.d) for s in b.b};self.cache={};self.trace=[]
    def fit(self,sp):
        sp=tuple(sp)
        if sp in self.cache:return self.cache[sp]
        st=time.perf_counter();A=np.column_stack([self.T[j,s] for j,s in enumerate(sp)]);V=np.column_stack([self.V[j,s] for j,s in enumerate(sp)]);G=A.T@A;z=A.T@self.yt;J=la.block_diag(*(self.b.j[s] for s in sp)) if self.kind=='jump' else np.eye(self.p);R=J.T@J;records=[]
        for w in W:
            M=G+self.n*(RIDGE*np.eye(self.p)+w*R);c=la.solve(M,z,assume_a='pos',check_finite=False);records.append(dict(spaces=list(sp),weight=w,val=rmse(self.yv,V@c),train=rmse(self.yt,A@c),coef=c.tolist(),normal_eq=float(np.max(abs(M@c-z)))))
        self.trace.extend(records);best=dict(min(records,key=lambda r:r['val']),fit_seconds=time.perf_counter()-st);self.cache[sp]=best;return best
    def search(self,dicti):
        # Counts/times of standalone methods including cached trials used by each method.
        used=set()
        def f(sp):used.add(tuple(sp));return self.fit(sp)
        def cost():return (len(used)*len(W),sum(self.cache[k]['fit_seconds'] for k in used))
        com=min([f((s,)*self.d) for s in dicti],key=lambda r:r['val']);cc=cost();ind=com
        for j in range(self.d):
            inc=ind;opts=[inc]
            for s in dicti:
                if s!=inc['spaces'][j]:
                    sp=inc['spaces'].copy();sp[j]=s;opts.append(f(sp))
            ind=min(opts,key=lambda r:r['val'])
        return com,ind,cc,cost()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seed',type=int,choices=SEEDS,required=True);args=ap.parse_args();out=args.out;out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    files=[args.data/(x+'.csv') for x in ('train','validation','test')];data=np.concatenate([np.loadtxt(p,delimiter=',') for p in files]);assert len(data)==283;gr=connected_components(squareform(pdist(data[:,:7],metric='chebyshev'))<=1+1e-9,directed=False)[1];splits=[(seed,j,idx) for seed in (args.seed,) for j,idx in enumerate(plans(gr,seed))];dump(out/'splits.json',dict(groups=gr.tolist(),sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},splits=[dict(seed=s,fold=j,train=t.tolist(),validation=v.tolist(),test=e.tolist()) for s,j,(t,v,e) in splits]))
    dump(out/'protocol.json',dict(seeds=SEEDS,executed_seed=args.seed,sizes=SIZES,dictionary=D,trig=T,weights=W,ridge=RIDGE,transforms=['raw','log_age'],kinds=['jump','ridge'],status='exploratory corrected pilot only'))
    allsel=[];contexts=[];t0=time.perf_counter();bases={n:Basis(n) for n in SIZES}
    with (out/'candidates_before_test.jsonl').open('w') as trace:
        for seed,j,(ti,vi,ei) in splits:
            for transform,kind in [('raw','jump'),('raw','ridge'),('log_age','jump')]:
                x=data[:,:-1].copy();y=data[:,-1]
                if transform=='log_age':x[:,-1]=np.log(x[:,-1])
                lo=x[ti].min(0);hi=x[ti].max(0);span=np.where(hi>lo,hi-lo,1);x=(x-lo)/span*2-1;x[:,hi==lo]=0;outside=(abs(x)>1+1e-12).any(1);x=np.clip(x,-1,1);mu=y[ti].mean();sd=y[ti].std();ys=(y-mu)/sd
                for n in SIZES:
                    b=bases[n];s=Search(b,x[ti],ys[ti],x[vi],ys[vi],kind);b2=s.fit(('B',)*s.d);c,i,cc,ic=s.search(D);tc,t,tcost,tt=s.search(T);meta=dict(seed=seed,fold=j,n=n,transform=transform,kind=kind,stored=s.p,gauge_dimension=s.p-s.d+1,counts=[len(ti),len(vi),len(ei)],group_counts=[len(set(gr[ix])) for ix in (ti,vi,ei)],normalization=dict(lo=lo.tolist(),hi=hi.tolist(),mean=float(mu),sd=float(sd)))
                    sel={a:dict(r,solves=cost[0],seconds=cost[1]) for a,r,cost in [('b2',b2,(len(W),b2['fit_seconds'])),('common',c,cc),('independent',i,ic),('trig_common',tc,tcost),('trig_independent',t,tt)]}
                    allsel.append(dict(**meta,selected=sel));trace.write(json.dumps(dict(**meta,candidates=s.trace),separators=(',',':'))+'\n');contexts.append((b,x,ys,mu,sd,ti,vi,ei,outside,sel,meta))
                print(seed,j,transform,kind,round(time.perf_counter()-t0,1),flush=True)
    dump(out/'selected_before_test.json',allsel);seal=hashlib.sha256((out/'selected_before_test.json').read_bytes()).hexdigest();(out/'selection.sha256').write_text(seal+'\n');rows=[]
    for b,x,y,mu,sd,ti,vi,ei,outside,sel,meta in contexts:
        for arm,r in sel.items():
            sp=r['spaces'];c=np.asarray(r['coef']);at,ae=b.mat(x[ti],sp),b.mat(x[ei],sp);p=ae@c;nd=float(np.max(abs(p-b.native(x[ei],sp,c))));assert nd<1e-10
            J=la.block_diag(*(b.j[s] for s in sp)) if meta['kind']=='jump' else np.eye(len(c));AA=np.vstack([at,np.sqrt(len(ti)*RIDGE)*np.eye(len(c)),np.sqrt(len(ti)*r['weight'])*J]);yy=np.r_[y[ti],np.zeros(len(c)+len(J))];cs=la.lstsq(AA,yy,lapack_driver='gelsd')[0];delta=float(np.max(abs(ae@(cs-c))));assert delta<2e-6,delta
            er=(p-y[ei])*sd;om=outside[ei];rows.append(dict(**meta,arm=arm,rmse=float(np.sqrt(np.mean(er**2))),mae=float(np.mean(abs(er))),r2=float(1-np.sum(er**2)/np.sum(((y[ei]-y[ei].mean())*sd)**2)),val_rmse=r['val']*sd,spaces=sp,weight=r['weight'],solves=r['solves'],seconds=r['seconds'],native_delta=nd,svd_delta=delta,outside_rows=int(om.sum()),outside_rmse=float(np.sqrt(np.mean(er[om]**2))) if om.any() else None,inside_rmse=float(np.sqrt(np.mean(er[~om]**2))) if (~om).any() else None))
    dump(out/'results.json',dict(seal=seal,rows=rows,seconds=time.perf_counter()-t0));print('done',len(rows),'native',max(r['native_delta'] for r in rows),'SVD',max(r['svd_delta'] for r in rows),flush=True)
if __name__=='__main__':main()
