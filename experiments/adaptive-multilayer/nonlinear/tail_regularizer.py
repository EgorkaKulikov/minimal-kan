"""Fixed-space knot-jump regularizer, with an equal-size coefficient ridge control."""
import numpy as np
import scipy.linalg as la
import torch
WEIGHTS=(0.,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2)
KINDS=('ridge','jump')

def jump_matrix(basis):
    """Rows: h^2 times right-minus-left second derivative at interior knots."""
    k=torch.arange(1,basis.n); t=basis.x[1:-1]
    j=basis.scatter(k,basis.eval_on(t,k,2))-basis.scatter(k-1,basis.eval_on(t,k-1,2))
    return ((basis.x[1]-basis.x[0])**2*j).detach().numpy()

def validate_jump(basis,frame):
    j=jump_matrix(basis); t=torch.linspace(-1,1,501,dtype=torch.float64)
    d=basis.dense(t).numpy(); a=la.lstsq(d,frame(t.numpy()),lapack_driver='gelsd')[0]
    rank=int(np.linalg.matrix_rank(j)); err=float(np.max(np.abs(j@a)))
    assert rank==basis.n-1 and err<1e-10,(rank,err)
    assert np.max(np.abs(j@np.ones(j.shape[1])))<1e-12
    return {'rank':rank,'nullity':j.shape[1]-rank,'generator_jump_max':err}

def matrix_for(pair,jumps,kind):
    if kind=='ridge':return np.eye(2*jumps[0].shape[1])
    if kind=='jump':return la.block_diag(*(jumps[i] for i in pair))
    raise ValueError(kind)

def augmented(A,y,ridge,reg,weight):
    n,p=A.shape
    return np.vstack([A,np.sqrt(n*ridge)*np.eye(p),np.sqrt(n*weight)*reg]),np.r_[y,np.zeros(p+len(reg))]

def path(A,y,Av,yv,pair,jumps,ridge,original):
    """No test input; hidden coefficients and spaces held fixed. Include incumbent."""
    choices={}; trace={}
    for kind in KINDS:
        reg=matrix_for(pair,jumps,kind); candidates=[]
        for weight in WEIGHTS:
            if weight==0.:
                c=np.asarray(original).copy()
            else:
                M,Y=augmented(A,y,ridge,reg,weight)
                c=la.lstsq(M,Y,lapack_driver='gelsd')[0]
            candidates.append(dict(weight=weight,c=c.tolist(),val=float(np.sqrt(np.mean((Av@c-yv)**2))),train=float(np.sqrt(np.mean((A@c-y)**2)))))
        choices[kind]=min(candidates,key=lambda r:r['val']);trace[kind]=candidates
    return choices,trace
