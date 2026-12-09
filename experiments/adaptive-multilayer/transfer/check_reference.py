"""Independent uniform-grid basis replay; no native KAN and no new training.
The default fixtures are the original committed PR #9 reference files.
"""
import argparse, csv, json, struct
from pathlib import Path
import numpy as np
import scipy.linalg as la
import torch
from transfer_targets import TARGETS, jobs, OLD_SEEDS, target

ref=Path(__file__).resolve().parent.parent/'nonlinear'/'reference'
parser=argparse.ArgumentParser()
parser.add_argument('--states',type=Path,default=ref/'primary_selected.jsonl')
parser.add_argument('--metrics',type=Path,default=ref/'results.csv')
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
rows=[r for line in args.states.read_text().splitlines() if (r:=json.loads(line))['seed']==440001]
modes=('alternating_common_output','alternating_fixed_hidden','alternating_all','frozen_output_budget')
rows=sorted(rows,key=lambda r:modes.index(r['mode']))
assert tuple(r['mode'] for r in rows)==modes
def fnv(a):
    h=2166136261
    for b in struct.pack('<'+'d'*len(a),*a): h=((h^b)*16777619)&0xffffffff
    return format(h,'x')
assert [(fnv(r['h']),fnv(r['c'])) for r in rows]==[('445cb232','79bfecb'),('57ed2c77','d22db5bb'),('14d2f091','70ff0f8d'),('bcf5d9e','4c7b2cb4')]

# For symmetric shift-invariant generating spaces on a uniform grid, the
# local kernel formulas reduce to K(t)/(2 K(h)) on each outer active weight.
H=.2; N=10; W=12; knots=np.linspace(-1,1,N+1)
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
def old_target(x):
    u=.43*(np.sin(2*x[:,0])+x[:,1]);v=.43*(-x[:,0]+np.sinh(x[:,1])/np.sinh(1.));return np.sin(4*u+.2)+.6*(np.cosh(3*v)-1)
def points(n,s):return (2*torch.rand(n,2,generator=torch.Generator().manual_seed(s),dtype=torch.float64)-1).numpy()
def mesh(t):return np.stack(np.meshgrid(t,t,indexing='ij'),axis=-1).reshape(-1,2)
def rmse(y,z):return float(np.sqrt(np.mean((y-z)**2)))
xt,xv,xe=[points(n,440001+d) for n,d in [(512,0),(512,100),(4096,200)]];xg=mesh(np.linspace(-1,1,201))
yt,yv,ye,yg=map(old_target,(xt,xv,xe,xg))
with args.metrics.open() as f:
    refrows={r['mode']:r for r in csv.DictReader(f) if int(r['seed'])==440001 and r['rule']=='coverage' and r['kind']=='jump' and r['mode'] in modes}
assert set(refrows)==set(modes)
expected=[tuple(float(refrows[r['mode']][key]) for key in ('test','grid_rmse','grid_max_abs')) for r in rows]
report={'scope':'Independent NumPy basis evaluation and SVD replay of four previously fitted states; no native KAN or retraining','seed':440001,'states':[],'bases':[],'target_checks':[]}
for r,ref in zip(rows,expected):
    h=np.array(r['h']).reshape(2,2,W);c=np.array(r['c']);sp=r['spaces'];pair=r['pair']
    def z(x):return np.column_stack([sum(basis(sp[2*q+j],x[:,j])@h[q,j] for j in range(2)) for q in range(2)])
    zs=[z(x) for x in (xt,xv,xe,xg)];AA=[np.column_stack([basis(i,v[:,q]) for q,i in enumerate(pair)]) for v in zs];A,Av,B,Bg=AA
    vals=[rmse(ye,B@c),rmse(yg,Bg@c),float(max(abs(Bg@c-yg)))];delta=max(abs(np.array(vals)-ref));assert delta<1e-11
    assert abs(rmse(yt,A@c)-r['train'])<1e-11 and abs(rmse(yv,Av@c)-r['val'])<1e-11
    J=la.block_diag(*(jump(i) for i in pair));M=np.vstack([A,np.sqrt(512*1e-9)*np.eye(24),np.sqrt(512*r['weight'])*J]);cs=la.lstsq(M,np.r_[yt,np.zeros(24+len(J))],lapack_driver='gelsd')[0];sd=float(max(abs(B@(cs-c))));assert sd<1e-9
    maxz=float(max(abs(v).max() for v in zs));assert maxz<=.99+1e-10
    report['states'].append(dict(mode=r['mode'],test_rmse=vals[0],grid_rmse=vals[1],grid_max_abs=vals[2],max_metric_delta=float(delta),svd_prediction_delta=sd,max_hidden_abs=maxz))
t=np.linspace(-1,1,501);x_fd=np.linspace(-.985,.985,777);x_fd=x_fd[np.min(abs(x_fd[:,None]-knots),axis=1)>1e-4];eps=1e-6
for i,(fam,w) in enumerate(specs):
    A=basis(i,t);J=jump(i);frame=np.column_stack([np.ones_like(t),t if fam=='B' else np.sin(w*t) if fam=='T' else np.sinh(w*t),t*t if fam=='B' else np.cos(w*t) if fam=='T' else np.cosh(w*t)])
    coef=la.lstsq(A,frame,lapack_driver='gelsd')[0];err=float(max(abs(J@coef).ravel()));rank=int(np.linalg.matrix_rank(J));fd=float(np.max(abs((basis(i,x_fd+eps)-basis(i,x_fd-eps))/(2*eps)-basis(i,x_fd,1))));assert rank==9 and err<1e-10 and fd<1e-7
    report['bases'].append(dict(spec=[fam,w],rank=rank,nullity=12-rank,kernel_max_abs=err,first_derivative_max_fd_delta=fd,partition_max_delta=float(max(abs(A.sum(1)-1))),min_basis=float(A.min())))
# Independently check the reduced-residual Jacobian against finite differences
# of an SVD-solved residual, on both active and inactive range constraints.
U=la.block_diag(*([la.null_space(np.r_[np.ones(W),-np.ones(W)][None,:])]*2))
S=la.block_diag(*([np.diff(np.eye(W),n=2,axis=0)]*4))*np.sqrt(512*1e-7)
Rg=np.sqrt(512*1e-9)*np.eye(24);Y=np.r_[yt,np.zeros(24)]
def range_retract(raw):
    h=(U@raw).reshape(2,2,W);J=np.eye(48);active=0
    for q in range(2):
        lo=h[q].min(1).sum();hi=h[q].max(1).sum();b=max(-lo,hi)
        if b>.99:
            active+=1;v=h[q].ravel().copy();g=np.zeros(24)
            if -lo>hi:g[np.arange(2)*W+h[q].argmin(1)]=-1
            else:g[np.arange(2)*W+h[q].argmax(1)]=1
            J[q*24:(q+1)*24,q*24:(q+1)*24]=.99/b*(np.eye(24)-np.outer(v,g)/b)
            h[q]*=.99/b
    return h.ravel(),J@U,active
rng=np.random.default_rng(7193);report['reduced_jacobian']=[]
for state in rows:
    sp,pair=state['spaces'],state['pair']
    D=[np.column_stack([basis(sp[2*q+j],xt[:,j]) for j in range(2)]) for q in range(2)]
    def system(raw):
        h,M,active=range_retract(raw);z=np.column_stack([D[q]@h.reshape(2,24)[q] for q in range(2)])
        A=np.vstack([np.column_stack([basis(i,z[:,q]) for q,i in enumerate(pair)]),Rg]);return h,M,active,z,A
    def residual(raw):
        h,M,active,z,A=system(raw);c=la.lstsq(A,Y,lapack_driver='gelsd')[0]
        return np.r_[A@c-Y,S@h,np.sqrt(512*1e-9)*raw]
    for scale in (.65,1.7):
        raw=scale*(U.T@np.array(state['h']))+.002*rng.normal(size=46);h,M,active,z,A=system(raw)
        Q,R=la.qr(A,mode='economic');c=la.solve_triangular(R,Q.T@Y);r=A@c-Y
        V=np.zeros((536,48));Z=np.zeros((24,48))
        for q,i in enumerate(pair):
            dB=basis(i,z[:,q],1);V[:512,24*q:24*(q+1)]=(dB@c[12*q:12*(q+1)])[:,None]*D[q]
            Z[12*q:12*(q+1),24*q:24*(q+1)]=(dB.T*r[:512])@D[q]
        J=V-Q@(Q.T@V)-Q@la.solve_triangular(R.T,Z,lower=True)
        J=np.vstack([np.vstack([J,S])@M,np.sqrt(512*1e-9)*np.eye(46)])
        for k in range(3):
            v=rng.normal(size=46);v/=la.norm(v);eps=1e-6;fd=(residual(raw+eps*v)-residual(raw-eps*v))/(2*eps)
            err=float(la.norm(J@v-fd)/max(1.,la.norm(fd)));assert err<1e-5
            report['reduced_jacobian'].append(dict(mode=state['mode'],scale=scale,active_hidden_nodes=active,direction=k,relative_delta=err))
for f in TARGETS:
    v=target(xg,f).reshape(201,201);mixed=v-v[:,[0]]-v[[0],:]+v[0,0];assert np.isfinite(v).all() and np.max(abs(mixed))>1e-3
    report['target_checks'].append(dict(family=f,finite_grid=True,max_rectangular_difference=float(np.max(abs(mixed))),min=float(v.min()),max=float(v.max())))
allseeds=[s+d for s in (*OLD_SEEDS,*(s for _,s in jobs('pilot')),*(s for _,s in jobs('confirm'))) for d in (0,100,200)];assert len(allseeds)==len(set(allseeds))==192
report['seed_streams_distinct']=len(allseeds);args.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
