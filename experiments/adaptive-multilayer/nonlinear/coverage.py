"""Label-free coverage correction of validation risk for fixed hidden states.
For augmented design M, q(b)=b^T (M^T M)^(-1) b is a posterior
variance proxy, not a calibrated confidence interval. No test data used.
"""
import numpy as np
import scipy.linalg as la
from tail_regularizer import WEIGHTS,KINDS,matrix_for,augmented
PROBE_N=80

def probes():
    t=-1+(np.arange(PROBE_N)+.5)*2/PROBE_N
    return np.stack(np.meshgrid(t,t,indexing='ij'),axis=-1).reshape(-1,2)

def strata(z,zt):
    outside=(z<zt.min(0))|(z>zt.max(0))
    return outside[:,0].astype(int)+2*outside[:,1].astype(int)

def grams(A,groups):
    return np.stack([A[groups==k].T@A[groups==k]/len(A) for k in range(4)])

def coverage_path(A,y,Av,yv,Ap,zt,zv,zp,pair,jumps,ridge,trace):
    gv,gp=strata(zv,zt),strata(zp,zt)
    Cv,Cp=grams(Av,gv),grams(Ap,gp)
    sigma2=float(np.sum((A@np.asarray(trace['jump'][0]['c'])-y)**2)/(len(y)-A.shape[1]))
    selected={}; records={}
    for kind in KINDS:
        reg=matrix_for(pair,jumps,kind);rows=[]
        for r in trace[kind]:
            M,_=augmented(A,y,ridge,reg,r['weight']);_,R=la.qr(M,mode='economic',check_finite=False)
            X=la.solve_triangular(R,np.eye(R.shape[0]),check_finite=False);Hinv=X@X.T
            qv=np.einsum('kij,ji->k',Cv,Hinv);qp=np.einsum('kij,ji->k',Cp,Hinv)
            correction=sigma2*float(np.maximum(qp-qv,0).sum())
            rows.append(dict(**r,correction=correction,score=r['val']**2+correction,q_probe=qp.tolist(),q_validation=qv.tolist()))
        records[kind]=rows;selected[kind]=min(rows,key=lambda x:x['score'])
    return selected,records,dict(sigma2=sigma2,validation_counts=np.bincount(gv,minlength=4).tolist(),probe_counts=np.bincount(gp,minlength=4).tolist())
