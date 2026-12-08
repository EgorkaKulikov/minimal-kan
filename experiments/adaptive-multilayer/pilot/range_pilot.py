"""Range-constrained [2,2,1] MS-KAN with all six spaces selectable.
Variable projection of output coefficients, Adam on hidden coefficients,
validation-selected greedy basis replacement. Only train/val in search.
No modifications to minimal-kan source.
"""
import argparse, json, math, sys, time, warnings
from pathlib import Path
from itertools import product
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from rotation_pilot import rotate, points, rmse, dump, DT, SPECS, NAMES
from range_projection import hidden_range_bound, project_hidden_range_
N=10; W=N+2; RIDGE=1e-9; SEEDS=[20260301,20260302,20260303]; LR=.008
INIT_STEPS=200; SWITCH_STEPS=60; CHECK=20

def target(x):
    # A truly nonlinear latent transformation, not a rotation.
    u=.43*(torch.sin(2*x[:,0])+x[:,1]);v=.43*(-x[:,0]+torch.sinh(x[:,1])/math.sinh(1.))
    return torch.sin(4*u+.2)+.6*(torch.cosh(3*v)-1)

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--repo',type=Path,required=True);pa.add_argument('--out',type=Path,required=True);pa.add_argument('--seed',type=int,choices=SEEDS);a=pa.parse_args();seeds=SEEDS if a.seed is None else [a.seed];a.out.mkdir(parents=True,exist_ok=False);sys.path.insert(0,str(a.repo/'src'))
    from minimal_kan.basis import Poly,LocalTrig,LocalHyp,MinimalSplineBasis
    from minimal_kan.nn import KAN,EdgeSpec
    torch.set_num_threads(1);torch.set_default_dtype(DT)
    # Known and tracked by explicit clip counters instead of repeated library warnings.
    warnings.filterwarnings('ignore',message='.*of the inputs lie outside.*',category=RuntimeWarning)
    def gen(i):
        fam,s=SPECS[i];return {'B':lambda:Poly(),'T':lambda:LocalTrig(s),'H':lambda:LocalHyp(s)}[fam]()
    bases=[MinimalSplineBasis.uniform(N,-1.,1.,gen(i)) for i in range(len(SPECS))]
    t=torch.linspace(-1,1,1001); grids=[b.dense(t) for b in bases];eye=torch.eye(2*W)
    # For these uniform symmetric families, each outer active basis function is
    # K(u)/(2*K(h)) or K(v)/(2*K(h)). K increases on [0,h] since gamma*h<pi.
    # Hence both outer functions lie in [0,1/2]; the middle is 1 minus their sum.
    # The coefficients therefore bound each edge for the whole input interval.
    for A in grids:
        assert float(A.min())>=-1e-12 and float((A.sum(1)-1).abs().max())<1e-12
    def project(h):
        project_hidden_range_(h.view(2,2,W), limit=.99)
        return h
    def bound(h):
        return float(hidden_range_bound(h.view(2,2,W)).max())
    def d1(x):return [[b.dense(x[:,p]) for b in bases] for p in range(2)]
    def hidden(D,h,sp):
        return torch.stack([sum(D[p][sp[2*q+p]]@h[2*q+p] for p in range(2)) for q in range(2)],1)
    def d2(z,sp):return torch.cat([bases[sp[4+q]].dense(z[:,q]) for q in range(2)],1)
    def output_solve(A,y):
        # Exact full-rank ridge least squares; the shared constant causes a null
        # direction without regularization. Objective = MSE + RIDGE*||c||^2.
        with torch.no_grad():
            M=torch.cat([A.detach(),math.sqrt(len(y)*RIDGE)*eye],0);b=torch.cat([y,torch.zeros(2*W)])
            return torch.linalg.lstsq(M,b[:,None],driver='gels').solution[:,0]
    def objective(D,h,sp,y):
        z=hidden(D,h,sp);A=d2(z,sp);c=output_solve(A,y);pred=A@c
        # Range penalty reduces clipping-induced dead gradients; shared by all methods.
        return ((pred-y)**2).mean()+RIDGE*c.square().sum()+torch.relu(z.abs()-1).square().mean(),c,z
    def evaluate(D,h,c,sp,y):
        with torch.no_grad():
            z=hidden(D,h,sp);return rmse(y,d2(z,sp)@c),float((z.abs()>1).double().mean())
    def fit(Dt,Dv,yt,yv,sp,h0,steps):
        h=project(h0.clone().detach()).requires_grad_();opt=torch.optim.Adam([h],lr=LR);best=None
        for it in range(steps+1):
            obj,c,z=objective(Dt,h,sp,yt)
            assert torch.isfinite(obj)
            if it%CHECK==0 or it==steps:
                v,clip=evaluate(Dv,h,c,sp,yv)
                if best is None or v<best['val']:
                    best={'h':h.detach().clone(),'c':c.clone(),'sp':tuple(sp),'val':v,'step':it,'clip_val':clip,'train_rmse':rmse(yt,d2(z.detach(),sp)@c)}
            if it<steps:opt.zero_grad();obj.backward();assert torch.isfinite(h.grad).all();opt.step();project(h)
        assert bound(best['h'])<=.990000001
        return best
    def initial_angle(xt,yt):
        def obj(al):
            A=d2(rotate(xt,float(al)),[0]*6);c=output_solve(A,yt);return rmse(yt,A@c)**2
        gg=np.linspace(0,math.pi/2,17);j=int(np.argmin([obj(v) for v in gg]));r=minimize_scalar(obj,bounds=(gg[max(j-1,0)],gg[min(j+1,16)]),method='bounded');return float(r.x)
    def init_hidden(alpha,sp):
        co,si=math.cos(alpha),math.sin(alpha);w=[co/(co+si),si/(co+si),-si/(co+si),co/(co+si)]
        return torch.stack([torch.linalg.lstsq(grids[sp[i]],(t*w[i])[:,None],driver='gelsd').solution[:,0] for i in range(4)])
    def transfer(best,new_sp,edge):
        h=best['h'].clone()
        if edge<4 and best['sp'][edge]!=new_sp[edge]:
            old=grids[best['sp'][edge]]@h[edge];h[edge]=torch.linalg.lstsq(grids[new_sp[edge]],old[:,None],driver='gelsd').solution[:,0]
        return h
    def network(r,x):
        sp=r['sp'];first=[[EdgeSpec(gen(sp[2*q+p]),n=N) for p in range(2)] for q in range(2)];last=[EdgeSpec(gen(i),n=N) for i in sp[4:]];net=KAN([2,2,1],[first,last],base=None)
        with torch.no_grad():
            for q,p in product(range(2),repeat=2):
                layer=net.layers[0];g,j=layer.edge_slot(q,p);layer.params[g][j].copy_(r['h'][2*q+p])
            for p in range(2):
                layer=net.layers[1];g,j=layer.edge_slot(0,p);layer.params[g][j].copy_(r['c'][p*W:(p+1)*W])
            assert net.n_trainable()==6*W
            return net(x).squeeze(-1)
    def serial(r):return {k:(v.tolist() if isinstance(v,torch.Tensor) else v) for k,v in r.items()}
    dump(a.out/'protocol.json',{'status':'exploratory','target':'sin(4*u+.2)+.6*(cosh(3*v)-1); u=.43*(sin(2*x)+y), v=.43*(-x+sinh(y)/sinh(1))','seeds':seeds,'range_projection':'scale both incoming edge coefficient vectors jointly after each Adam step and before training, so their convex-hull bound lies in [-.99,.99]','sizes':[512,512,4096],'n':N,'dictionary':SPECS,'init_steps':INIT_STEPS,'switch_steps':SWITCH_STEPS,'lr':LR,'ridge':RIDGE,'hidden_range_penalty':1.,'common':'train each of 5 homogeneous specs from the same data-fitted rotation','independent':'one sweep over all 6 edges with five candidates per edge; each starts from prior best with projection; validation selects','common_budget_control':'continue selected homogeneous model with same 30 training chunks of 60 steps; same number of projected solves as independent sweep','test_policy':'sealed before evaluating all test predictions'})
    all_sel=[];trace=[];gradient_check=[];start=time.perf_counter()
    for seed in seeds:
        xt,xv=points(512,seed),points(512,seed+100);yt,yv=target(xt),target(xv);Dt,Dv=d1(xt),d1(xv);alpha=initial_angle(xt,yt)
        # Independent reduced-gradient finite difference check, nonzero residual.
        h=project(init_hidden(alpha,[0]*6)).requires_grad_();sp=(0,0,0,0,2,4);obj,_,_=objective(Dt,h,sp,yt);grad=torch.autograd.grad(obj,h)[0];direction=torch.randn(h.shape,generator=torch.Generator().manual_seed(seed));direction/=direction.norm();eps=1e-6
        with torch.no_grad():fd=float((objective(Dt,h+eps*direction,sp,yt)[0]-objective(Dt,h-eps*direction,sp,yt)[0])/(2*eps));ad=float((grad*direction).sum());assert abs(fd-ad)<1e-7+1e-4*abs(fd),(fd,ad)
        gradient_check.append({'seed':seed,'finite_difference':fd,'autograd':ad,'abs_delta':abs(fd-ad)})
        common=[]
        for i in range(len(SPECS)):
            spec=(i,)*6;r=fit(Dt,Dv,yt,yv,spec,init_hidden(alpha,spec),INIT_STEPS);common.append(r)
        best=min(common,key=lambda r:r['val']);b2=common[0];current=best;history=[]
        for edge in range(6):
            candidates=[]
            for i in range(len(SPECS)):
                sp=list(current['sp']);sp[edge]=i;r=fit(Dt,Dv,yt,yv,sp,transfer(current,sp,edge),SWITCH_STEPS);candidates.append(r)
            new=min([current]+candidates,key=lambda r:r['val']);history.append({'edge':edge,'previous':current['val'],'candidates':[{'sp':r['sp'],'val':r['val']} for r in candidates],'selected':new['sp'],'val':new['val']});current=new
        # Control for the extra optimization opportunity (same number of LS solves in the sweep).
        control=best
        for _ in range(6*len(SPECS)):
            r=fit(Dt,Dv,yt,yv,control['sp'],control['h'],SWITCH_STEPS)
            if r['val']<control['val']:control=r
        # Oracle check is a separate mathematical representation test, not a trained candidate.
        oracle=(1,0,0,3,2,4);fns=[lambda z:.43*torch.sin(2*z),lambda z:.43*z,lambda z:-.43*z,lambda z:.43*torch.sinh(z)/math.sinh(1.)];ho=torch.stack([torch.linalg.lstsq(grids[oracle[i]],fn(t)[:,None],driver='gelsd').solution[:,0] for i,fn in enumerate(fns)]);Ao=d2(hidden(Dt,ho,oracle),oracle);co=torch.linalg.lstsq(Ao,yt[:,None],driver='gelsd',rcond=1e-12).solution[:,0];oracle_train=rmse(yt,Ao@co);assert oracle_train<1e-11
        for mode,r in [('B2',b2),('common',best),('common_budget_control',control),('independent',current)]:all_sel.append(dict(r,seed=seed,mode=mode))
        trace.append({'seed':seed,'initial_angle':alpha,'oracle_train_rmse':oracle_train,'homogeneous':[{'spec':r['sp'],'val':r['val']} for r in common],'sweep':history})
        print('SELECTED',seed,[(r['mode'],[NAMES[i] for i in r['sp']],r['val']) for r in all_sel[-4:]],flush=True)
    dump(a.out/'selections_before_test.json',[serial(r) for r in all_sel]);dump(a.out/'search_trace.json',trace);results=[]
    with torch.no_grad():
        for r in all_sel:
            x=points(4096,r['seed']+200);y=target(x);z=hidden(d1(x),r['h'],r['sp']);pr=d2(z,r['sp'])@r['c'];pr2=network(r,x);delta=float((pr-pr2).abs().max());assert delta<1e-10;assert not bool((z.abs()>1).any())
            results.append({'seed':r['seed'],'mode':r['mode'],'spaces':[NAMES[i] for i in r['sp']],'train_rmse':r['train_rmse'],'val_rmse':r['val'],'test_rmse':rmse(y,pr),'clip_test':float((z.abs()>1).double().mean()),'certified_hidden_bound':bound(r['h']),'forward_max_delta':delta})
    groups=[]
    for mode in ['B2','common','common_budget_control','independent']:
        rr=[r for r in results if r['mode']==mode];e=[r['test_rmse'] for r in rr];groups.append({'mode':mode,'median_test_rmse':float(np.median(e)),'min':min(e),'max':max(e),'spaces':[r['spaces'] for r in rr]})
    dump(a.out/'results.json',{'rows':results,'groups':groups,'gradient_checks':gradient_check,'seconds':time.perf_counter()-start});print(json.dumps(groups,indent=2),flush=True)
if __name__=='__main__':main()
