"""Section 7 independent replication and two controls. See README for scope."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# Limit tiny dense linear algebra to one thread, before importing numerical libs.
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm, lstsq
from scipy.optimize import minimize
import scipy
import torch

N = 14
H = 2 / N
LO, HI = 1e-4, (2*np.pi-0.001)/(3*H)
SEEDS = list(range(2026120910, 2026120920))
FIRST_SEEDS = list(range(2026120900, 2026120910))
SMOKE_SEED = 2026120900
CASES = [(scale,k) for scale in ('equal_variance','original') for k in (.5,1.,2.)]
NAMES = ['B','T4','T8','T12','H2','H4','H8','EP2,6','EP4,10']
MODES = ['B2','MS_common','MS_independent','Tri81','Tri297','Tri33','Tri65','Tri_refined']


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def points(seed):
    rng = np.random.default_rng(seed)
    return [rng.uniform(-1.,1.,(m,2)) for m in (512,512,4096)]


def oscillatory(x):
    u=(x+1)/2
    return np.sin(2*np.pi*u)+.25*np.sin(4*np.pi*u+.3)


def thermal(x,k):
    a=np.array([[1+k,-k],[-k,.5+k]])
    lam,v=np.linalg.eigh(a)
    weights=v[0]**2/lam
    return 2*(np.exp(-2*(x[:,None]+1)*lam)@weights)/weights.sum()


def targets(x):
    q,w=np.polynomial.legendre.leggauss(128);w=w/2
    def sd(y): return np.sqrt(w@((y-w@y)**2))
    g=oscillatory(x[:,0]);g_sd=sd(oscillatory(q))
    return np.column_stack([g+(g_sd/sd(thermal(q,k)) if s=='equal_variance' else 1)*thermal(x[:,1],k) for s,k in CASES])


class TriAxis:
    """Degree-2 half-angle sine recurrence on the uniformly extended grid.

    Constant sum is retained (no normalization). Formula is the three active
    columns of Zhou Eq. (2); derivative is w.r.t. physical frequency.
    """
    def __init__(self,x):
        self.k=np.minimum(np.floor((x+1)/H).astype(int),N-1)
        self.s=x-(-1+self.k*H)
        self.rows=np.arange(len(x))[:,None];self.cols=self.k[:,None]+np.arange(3)
        self.args=np.stack([H-self.s,self.s,self.s+H,2*H-self.s],axis=1)/2

    def __call__(self,omega,deriv=False):
        z=omega*self.args;a,b,c,d=np.sin(z).T
        den=np.sin(omega*H/2)*np.sin(omega*H)
        numer=np.stack([a*a,c*a+d*b,b*b],axis=1)
        out=np.zeros((len(self.k),N+2));out[self.rows,self.cols]=numer/den
        if not deriv:return out
        ap,bp,cp,dp=(self.args*np.cos(z)).T
        dn=(H/2)*np.cos(omega*H/2)*np.sin(omega*H)+H*np.sin(omega*H/2)*np.cos(omega*H)
        np_=np.stack([2*a*ap,cp*a+c*ap+dp*b+d*bp,2*b*bp],axis=1)
        dout=np.zeros_like(out);dout[self.rows,self.cols]=(np_-numer*(dn/den))/den
        return out,dout


def recurrence(x,w):
    """Independent full recurrence (including two exterior knots per side)."""
    t=-1+H*np.arange(-2,N+3)
    a=((x[:,None]>=t[:-1])&(x[:,None]<t[1:])).astype(float)
    for degree in (1,2):
        n=a.shape[1]-1
        left=np.sin(w*(x[:,None]-t[:n])/2)/np.sin(w*(t[degree:degree+n]-t[:n])/2)
        right=np.sin(w*(t[degree+1:degree+1+n]-x[:,None])/2)/np.sin(w*(t[degree+1:degree+1+n]-t[1:n+1])/2)
        a=left*a[:,:-1]+right*a[:,1:]
    return a


def design(a,b):
    # Both edge bases span constants; remove the last second-edge column to
    # eliminate the one exact redundancy. All fitted functions are preserved.
    return np.column_stack([a,b[:,:-1]])


def solve(a,y):
    # Fast full-rank solve; independently checked against SVD below.
    c=cho_solve(cho_factor(a.T@a,check_finite=False),a.T@y,check_finite=False)
    return c


def errors(a,y,c): return np.sqrt(np.mean((a@c-y)**2,axis=0))


def checks(bases):
    rng=np.random.default_rng(20261208);x=np.sort(rng.uniform(-1,1,777));t=torch.as_tensor(x)
    from minimal_kan.basis import LocalTrig
    from minimal_kan.basis import MinimalSplineBasis
    discrepancies=[]
    for w in (LO,.1,2.,4.,8.,12.,HI):
        a=TriAxis(x)(w);b=recurrence(x,w)
        lib=MinimalSplineBasis.uniform(N,-1.,1.,LocalTrig(w)).dense(t).numpy()
        discrepancies.append([float(np.max(np.abs(a-b))),float(np.max(np.abs(a/a.sum(1,keepdims=True)-lib)))])
    assert np.max(discrepancies)<2e-13,discrepancies
    allx=points(42)[0];y=targets(allx);ax=[TriAxis(allx[:,i]) for i in (0,1)]
    svd_delta=[];grad_delta=[];conds=[]
    for w1,w2 in [(LO,HI),(HI,HI),(4.,8.),(.1,.2),(6.,3.)]:
        a=design(ax[0](w1),ax[1](w2));c=solve(a,y);cs=lstsq(a,y,lapack_driver='gelsd')[0];svd_delta.append(float(np.max(np.abs(a@(c-cs)))));conds.append(float(np.linalg.cond(a)))
    for w1,w2 in [(2.,3.),(4.,8.),(12.,11.)]:
        f=objective(ax,y[:,0]);_,g=f(np.array([w1,w2]));eps=1e-4
        fd=np.array([(f(np.array([w1,w2])+eps*e)[0]-f(np.array([w1,w2])-eps*e)[0])/(2*eps) for e in np.eye(2)])
        grad_delta.append(float(np.max(np.abs(g-fd))))
    assert max(svd_delta)<1e-10 and max(grad_delta)<1e-9,(svd_delta,grad_delta)
    for k in (.5,1.,2.):
        A=np.array([[1+k,-k],[-k,.5+k]]);star=np.linalg.solve(A,np.array([1.,0.]));xx=np.linspace(-1,1,51)
        ref=np.array([2*(expm(-2*(z+1)*A)@star)[0]/star[0] for z in xx]);assert np.max(abs(ref-thermal(xx,k)))<1e-13
    for b in bases:
        assert float((b.dense(t).sum(1)-1).abs().max())<1e-12
    return {'recurrence_and_library_max_deltas':np.max(discrepancies,axis=0).tolist(),'svd_prediction_max_delta':max(svd_delta),'gradient_max_abs_delta':max(grad_delta),'max_checked_condition':max(conds),'thermal_matrix_exponential_check':True,'partition_of_unity_check':True}


def objective(axes,y):
    def f(w):
        aa,da=axes[0](w[0],True);bb,db=axes[1](w[1],True)
        a=design(aa,bb);c=solve(a,y);r=a@c-y
        return float(r@r/len(y)),2*np.array([r@(da@c[:N+2]),r@(db[:,:-1]@c[N+2:])])/len(y)
    return f


def tri_eval(axes,vs,y,yv,w):
    a=design(axes[0](w[0]),axes[1](w[1]));c=solve(a,y);v=design(vs[0](w[0]),vs[1](w[1]));return c,errors(a,y,c),errors(v,yv,c)


def row(w,c,tr,va):return {'shape':list(map(float,w)),'coefficients':c.tolist(),'train_rmse':float(tr),'validation_rmse':float(va)}


def best(rows):return min(rows,key=lambda r:r['validation_rmse'])


def adam(axes,vs,y,yv):
    allrows=[];short=[]
    # Original 9 starts, 32 Adam updates; training reduced MSE, validation selection.
    for p in (.1,.45,.8):
        for q in (.1,.45,.8):
            theta=np.log(np.array([p,q])/(1-np.array([p,q])));m=np.zeros(2);v=np.zeros(2)
            for step in range(33):
                sig=1/(1+np.exp(-theta));w=LO+(HI-LO)*sig
                aa,da=axes[0](w[0],True);bb,db=axes[1](w[1],True)
                a=design(aa,bb);c=solve(a,y);res=a@c-y
                tr=np.sqrt(np.mean(res**2));va=errors(design(vs[0](w[0]),vs[1](w[1])),yv,c)
                r=row(w,c,tr,va);allrows.append(r)
                if step<=8:short.append(r)
                if step==32:break
                g=2*np.array([res@(da@c[:N+2]),res@(db[:,:-1]@c[N+2:])])/len(y)
                g=g*(HI-LO)*sig*(1-sig)
                m=.9*m+.1*g;v=.999*v+.001*g*g
                theta-=.2*(m/(1-.9**(step+1)))/(np.sqrt(v/(1-.999**(step+1)))+1e-8)
    return best(short),best(allrows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--first-series',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.repo/'src'))
    from minimal_kan.basis import MinimalSplineBasis,Poly,LocalTrig,LocalHyp,ExpPair
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    bases=[MinimalSplineBasis.uniform(N,-1.,1.,g) for g in [Poly(),*[LocalTrig(w) for w in (4,8,12)],*[LocalHyp(w) for w in (2,4,8)],ExpPair(2,6),ExpPair(4,10)]]
    seeds=[SMOKE_SEED] if a.smoke else FIRST_SEEDS if a.first_series else SEEDS;ng=17 if a.smoke else 65;grid=np.linspace(LO,HI,ng)
    proto={'status':'independent replication, original split archive and author source unavailable','source_base':'ab9fc0e5e3c2880c2864d4679b486aedd22c1dd9','seeds':seeds,'sample_sizes':[512,512,4096],'cases':CASES,'dictionary':NAMES,'n_intervals':N,'stored_coefficients':32,'effective_linear_rank':31,'grid_frequencies':grid.tolist(),'adam_updates':32,'refinement':'three distinct best train local grid minima plus best validation grid point; bounded L-BFGS-B minimizes train MSE; include grid and Adam states in final validation pool','selection':'minimum validation RMSE; no refit or test-driven selection','versions':{'python':sys.version.split()[0],'torch':torch.__version__,'numpy':np.__version__,'scipy':scipy.__version__},'script_sha256':digest(Path(__file__))}
    dump(a.out/'protocol.json',proto);dump(a.out/'checks.json',checks(bases));started=time.perf_counter();selected=[];scans=[]
    for seed in seeds:
        xt,xv,_=points(seed);yt,yv=targets(xt),targets(xv)
        ms=[[b.dense(torch.as_tensor(x[:,d])).numpy() for b in bases] for x in (xt,xv) for d in (0,1)]
        candidates=[[] for _ in CASES]
        for i in range(9):
            for j in range(9):
                tr,va=design(ms[0][i],ms[1][j]),design(ms[2][i],ms[3][j]);c=solve(tr,yt);te,ve=errors(tr,yt,c),errors(va,yv,c)
                for k in range(6):candidates[k].append(row((i,j),c[:,k],te[k],ve[k]))
        axes=[TriAxis(xt[:,i]) for i in (0,1)];vs=[TriAxis(xv[:,i]) for i in (0,1)]
        ga=[[ax(w) for w in grid] for ax in axes];gv=[[ax(w) for w in grid] for ax in vs]
        tra=np.empty((ng,ng,6));val=np.empty_like(tra);co=np.empty((ng,ng,31,6))
        for i in range(ng):
            for j in range(ng):
                tr,va=design(ga[0][i],ga[1][j]),design(gv[0][i],gv[1][j]);c=solve(tr,yt);co[i,j]=c;tra[i,j]=errors(tr,yt,c);val[i,j]=errors(va,yv,c)
        for k,case in enumerate(CASES):
            def gridrow(i,j):return row((grid[i],grid[j]),co[i,j,:,k],tra[i,j,k],val[i,j,k])
            original=candidates[k];b2=original[0];common=best([r for r in original if r['shape'][0]==r['shape'][1]]);ind=best(original)
            short,long=adam(axes,vs,yt[:,k],yv[:,k])
            ij=np.unravel_index(np.argmin(val[::2,::2,k]),val[::2,::2,k].shape);coarse=gridrow(2*ij[0],2*ij[1]);ii,jj=np.unravel_index(np.argmin(val[:,:,k]),val[:,:,k].shape);fine=gridrow(ii,jj)
            # Select distinct local training minima (including boundary) and one validation seed.
            loc=[]
            for i in range(ng):
                for j in range(ng):
                    z=tra[i,j,k]
                    if z<=tra[max(0,i-1):i+2,max(0,j-1):j+2,k].min():loc.append((z,i,j))
            starts=[(i,j) for _,i,j in sorted(loc)[:3]];starts=list(dict.fromkeys(starts+[(ii,jj)]));ref=[]
            fun=objective(axes,yt[:,k]);evals=0
            for i,j in starts:
                # Scale small reduced MSE to avoid premature termination.
                def scaled(w):
                    f,g=fun(w);return 1e6*f,1e6*g
                opt=minimize(scaled,[grid[i],grid[j]],jac=True,method='L-BFGS-B',bounds=[(LO,HI)]*2,options={'ftol':1e-13,'gtol':1e-8,'maxiter':200,'maxls':40});evals+=int(opt.nfev)
                c,tr,va=tri_eval(axes,vs,yt[:,k],yv[:,k],opt.x);rr=row(opt.x,c,tr,va);rr.update(success=bool(opt.success),nfev=int(opt.nfev));ref.append(rr)
            refined=best([long,fine]+ref)
            for mode,r in zip(MODES,[b2,common,ind,short,long,coarse,fine,refined]):selected.append(dict(r,seed=seed,case=list(case),mode=mode))
            scans.append({'seed':seed,'case':list(case),'ms_candidates':[{'shape':r['shape'],'train_rmse':r['train_rmse'],'validation_rmse':r['validation_rmse']} for r in original],'local_refinements':ref,'refinement_objective_evals':evals,'best_train_grid':float(tra[:,:,k].min()),'best_train_refined':min([float(tra[:,:,k].min())]+[r['train_rmse'] for r in ref])})
        print('selected',seed,'seconds',round(time.perf_counter()-started,2),flush=True)
    dump(a.out/'selections_before_test.json',selected);dump(a.out/'scan_summary.json',scans);seal=digest(a.out/'selections_before_test.json')
    rows=[];max_selected_svd_delta=0.;max_selected_cond=0.
    for r in selected:
        xt,_,xe=points(r['seed']);k=CASES.index(tuple(r['case']));y=targets(xe)[:,k]
        if r['mode'].startswith('Tri'):
            mats=[TriAxis(xe[:,d])(r['shape'][d]) for d in (0,1)]
            train_mats=[TriAxis(xt[:,d])(r['shape'][d]) for d in (0,1)]
        else:
            mats=[bases[int(r['shape'][d])].dense(torch.as_tensor(xe[:,d])).numpy() for d in (0,1)]
            train_mats=[bases[int(r['shape'][d])].dense(torch.as_tensor(xt[:,d])).numpy() for d in (0,1)]
        train_design=design(*train_mats);test_design=design(*mats);cc=np.array(r['coefficients'])
        svd=lstsq(train_design,targets(xt)[:,k],lapack_driver='gelsd')[0]
        max_selected_svd_delta=max(max_selected_svd_delta,float(np.max(np.abs(test_design@(svd-cc)))))
        max_selected_cond=max(max_selected_cond,float(np.linalg.cond(train_design)))
        err=errors(test_design,y,cc);rows.append(dict(seed=r['seed'],case=r['case'],mode=r['mode'],shape=r['shape'],train_rmse=r['train_rmse'],validation_rmse=r['validation_rmse'],test_rmse=float(err)))
    assert digest(a.out/'selections_before_test.json')==seal
    assert max_selected_svd_delta<1e-10,max_selected_svd_delta
    dump(a.out/'selected_svd_check.json',{'max_prediction_delta':max_selected_svd_delta,'max_condition':max_selected_cond,'models':len(selected)})
    groups=[]
    for case in CASES:
        rr=[r for r in rows if tuple(r['case'])==case];by={m:np.array([r['test_rmse'] for r in rr if r['mode']==m]) for m in MODES};i=by['MS_independent']
        groups.append({'case':case,'models':{m:{'median':float(np.median(v)),'q1':float(np.quantile(v,.25)),'q3':float(np.quantile(v,.75)),'independent_wins':int(np.sum(i<v)),'median_paired_reduction_pct':float(np.median((v-i)/v)*100)} for m,v in by.items()}})
    dump(a.out/'results.json',{'selection_sha256':seal,'rows':rows,'groups':groups});print(json.dumps(groups,indent=2),flush=True)


if __name__=='__main__':main()
