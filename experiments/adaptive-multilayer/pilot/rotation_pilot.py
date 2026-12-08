"""Exploratory two-layer structured MS-KAN: train a hidden rotation and select
output spaces independently. All coefficients are fitted on train only;
validation selects candidate; test is evaluated only after all selections.
Run: python rotation_pilot.py --repo /path/to/minimal-kan --out /path/to/output
This is not yet an unrestricted nonlinear-hidden-layer KAN.
"""
import argparse, json, math, sys, time
from pathlib import Path
from itertools import product
import numpy as np
import torch
from scipy.optimize import minimize_scalar

DT=torch.float64
N=10
SPECS=[('B',None),('T',2.),('T',4.),('H',1.),('H',3.)]
SEEDS=list(range(20260101,20260111))
TARGETS={'matched':{'alpha':0.37,'gamma':4.,'kappa':3.},'detuned':{'alpha':0.57,'gamma':3.4,'kappa':2.7}}
NAMES=['B','T2','T4','H1','H3']
GRID=np.linspace(0,math.pi/2,17)

def rotate(x,alpha):
    c,s=math.cos(alpha),math.sin(alpha)
    return (x@torch.tensor([[c,-s],[s,c]],dtype=DT))/(c+s)
def target(x,cfg):
    z=rotate(x,cfg['alpha']);return torch.sin(cfg['gamma']*z[:,0]+.2)+.6*(torch.cosh(cfg['kappa']*z[:,1])-1)
def points(n,seed):return 2*torch.rand(n,2,generator=torch.Generator().manual_seed(seed),dtype=DT)-1
def rmse(y,p):return float(torch.sqrt(torch.mean((y-p)**2)))
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False))
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--repo',type=Path,required=True);pa.add_argument('--out',type=Path,required=True);a=pa.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.repo/'src'))
    from minimal_kan.basis import Poly,LocalTrig,LocalHyp,MinimalSplineBasis
    from minimal_kan.nn import KAN,EdgeSpec
    torch.set_num_threads(1);torch.set_default_dtype(DT)
    def gen(i):
        fam,s=SPECS[i];return {'B':lambda:Poly(),'T':lambda:LocalTrig(s),'H':lambda:LocalHyp(s)}[fam]()
    bases=[MinimalSplineBasis.uniform(N,-1.,1.,gen(i)) for i in range(len(SPECS))]
    for b in bases:
        w=b.dense(torch.linspace(-1.,1.,1001));assert torch.isfinite(w).all();assert (w.sum(1)-1).abs().max()<1e-11
    def blocks(x,alpha):
        z=rotate(x,alpha);assert z.abs().max()<=1+1e-14
        return [[b.dense(z[:,d]) for b in bases] for d in range(2)]
    def design(x,alpha,pair):
        z=rotate(x,alpha);return torch.cat([bases[i].dense(z[:,d]) for d,i in enumerate(pair)],1)
    def solve(A,y):
        # shared constant -> rank deficiency. SVD minimum-norm solution.
        c=torch.linalg.lstsq(A,y[:,None],driver='gelsd',rcond=1e-12).solution[:,0]
        return c,rmse(y,A@c)
    def explicit_kan(alpha,pair,c,x):
        # Independent check: map the rotation into actual first-layer spline
        # coefficients, the fitted second layer into repository KAN, then compare.
        first=EdgeSpec(Poly(),n=N,a=-1.,b=1.)
        last=[EdgeSpec(gen(i),n=N,a=-1.,b=1.) for i in pair]
        net=KAN([2,2,1],[first,last],base=None,share_basis=False)
        t=torch.linspace(-1,1,201); co,si=math.cos(alpha),math.sin(alpha);W=[[co/(co+si),si/(co+si)],[-si/(co+si),co/(co+si)]]
        for q,p in product(range(2),repeat=2):
            layer=net.layers[0];g,r=layer.edge_slot(q,p);A=layer.basis_of(q,p).dense(t);val,_=solve(A,t*W[q][p]);layer.params[g][r].copy_(val)
        layer=net.layers[1]
        for p in range(2):
            g,r=layer.edge_slot(0,p);layer.params[g][r].copy_(c[p*(N+2):(p+1)*(N+2)])
        assert net.n_trainable()==72
        assert (net.layers[0](x)-rotate(x,alpha)).abs().max()<1e-12
        return net(x).squeeze(-1)
    # Predeclare protocol and targets before looking at test.
    dump(a.out/'protocol.json',{'status':'exploratory','n':N,'dictionary':SPECS,'seeds':SEEDS,'targets':TARGETS,'sizes':[1200,300,3000],'grid_angles':GRID.tolist(),'local_refine':'bounded scalar search on best grid angle adjacent interval','selection':'validation RMSE, candidates fit only on train','solver':'SVD gelsd rcond 1e-12','architecture':'structured [2,2,1], first layer restricted to a normalized rotation; independently selected output spaces','free_continuous_parameters':25,'stored_spline_coefficients_in_equivalent_KAN':72,'test_policy':'all choices sealed first'})
    rows=[];selected=[];oracle_checks=[];started=time.perf_counter()
    with torch.no_grad():
        for name,cfg in TARGETS.items():
            for seed in SEEDS:
                xt,xv=points(1200,seed),points(300,seed+100);yt,yv=target(xt,cfg),target(xv,cfg)
                pre=[blocks(xt,float(al)) for al in GRID];cand=[]
                if name=="matched":
                    oc,oe=solve(design(xt,cfg["alpha"],(2,4)),yt)
                    assert oe<1e-12
                    oracle_checks.append({"seed":seed,"train_rmse":oe,"angle":cfg["alpha"]})
                for pair in product(range(len(SPECS)),repeat=2):
                    solves=0
                    def objective(al):
                        nonlocal solves
                        solves+=1
                        _,r=solve(design(xt,float(al),pair),yt)
                        return r*r
                    scores=[]
                    for b in pre:
                        c,e=solve(torch.cat([b[d][i] for d,i in enumerate(pair)],1),yt);scores.append(e*e);solves+=1
                    j=int(np.argmin(scores));lo,hi=GRID[max(0,j-1)],GRID[min(len(GRID)-1,j+1)]
                    res=minimize_scalar(objective,bounds=(lo,hi),method='bounded',options={'xatol':1e-13,'maxiter':100})
                    alpha=float(res.x) if res.fun<scores[j] else float(GRID[j]);c,e=solve(design(xt,alpha,pair),yt);solves+=1
                    v=rmse(yv,design(xv,alpha,pair)@c)
                    cand.append({'pair':pair,'alpha':alpha,'train_rmse':e,'validation_rmse':v,'solves':solves,'coefficients':c.tolist()})
                for mode,allowed in [('B2',lambda p:p==(0,0)),('common',lambda p:p[0]==p[1]),('independent',lambda p:True)]:
                    eligible=[r for r in cand if allowed(r['pair'])];r=min(eligible,key=lambda r:r['validation_rmse']);selected.append(dict(r,target=name,seed=seed,mode=mode,candidates=len(eligible),total_solves=sum(c['solves'] for c in eligible)))
                rows.append({'target':name,'seed':seed,'candidates':cand});print('SELECTED',name,seed,[(r['mode'],[NAMES[i] for i in r['pair']],r['alpha'],r['validation_rmse']) for r in selected[-3:]],flush=True)
        dump(a.out/'all_candidate_training_validation.json',rows);dump(a.out/'selections_before_test.json',selected)
        results=[]
        for r in selected:
            cfg=TARGETS[r['target']];xe=points(3000,r['seed']+200);ye=target(xe,cfg);c=torch.tensor(r['coefficients']);pred=design(xe,r['alpha'],r['pair'])@c
            pred2=explicit_kan(r['alpha'],r['pair'],c,xe);delta=float((pred-pred2).abs().max());assert delta<1e-10,(r,delta)
            out={k:v for k,v in r.items() if k!='coefficients'};out.update(pair_names=[NAMES[i] for i in r['pair']],test_rmse=rmse(ye,pred),kan_forward_max_abs_delta=delta,angle_abs_error=abs(r['alpha']-cfg['alpha']));results.append(out)
        groups=[]
        for name in TARGETS:
            for mode in ('B2','common','independent'):
                rr=[r for r in results if r['target']==name and r['mode']==mode];es=[r['test_rmse'] for r in rr];groups.append({'target':name,'mode':mode,'median_test_rmse':float(np.median(es)),'min_test_rmse':min(es),'max_test_rmse':max(es),'chosen_pairs':[r['pair_names'] for r in rr],'median_alpha_abs_error':float(np.median([r['angle_abs_error'] for r in rr])),'median_lsq_solves':float(np.median([r['total_solves'] for r in rr]))})
        dump(a.out/'results.json',{'rows':results,'groups':groups,'oracle_checks':oracle_checks,'max_forward_difference':max(r['kan_forward_max_abs_delta'] for r in results),'seconds':time.perf_counter()-started,'torch':torch.__version__,'numpy':np.__version__})
        print(json.dumps(groups,indent=2),flush=True)
if __name__=='__main__':main()
