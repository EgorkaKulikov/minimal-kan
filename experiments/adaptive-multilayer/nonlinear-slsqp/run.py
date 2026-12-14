"""Prospective alternating-space search with matched-fit controls.
No core-library changes. Test generated only after all selections are sealed.
"""
import argparse, json, math, sys, time
from pathlib import Path
from itertools import product
from batch_controller import check_deadline, write_json
from provenance import FINAL, REPO, SOURCE, eval_gate, read as load, schedule, sha
from fit_slsqp import SeriesFit, output_block
sys.path.insert(0, str(SOURCE))
from coverage import probes, coverage_path
from tail_regularizer import jump_matrix, validate_jump, path, augmented, matrix_for, WEIGHTS, KINDS
import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize_scalar
import torch

N=10; W=N+2; P=2*W; LIMIT=.99; RIDGE=1e-9; SMOOTH=1e-7; RAW_RIDGE=1e-9; MAX_NFEV=1000
SPECS=[('B',None),('T',2.),('T',4.),('H',1.),('H',3.)]
NAMES=['B','T2','T4','H1','H3']; SEEDS=list(range(440001,440011))+list(range(441001,441011))
ANGLES=np.linspace(0,math.pi/2,17); RESTARTS=np.linspace(0,math.pi/2,4)

def dump(path,obj):
    write_json(path, obj)
def points(n,seed):
    return 2*torch.rand(n,2,generator=torch.Generator().manual_seed(seed),dtype=torch.float64).numpy()-1

def target(x, regime):
    a,b,g,k=(2.,1.,4.,3.) if regime=="matched" else (2.3,1.2,3.4,2.7)
    u=.43*(np.sin(a*x[:,0])+x[:,1]); v=.43*(-x[:,0]+np.sinh(b*x[:,1])/np.sinh(b))
    return np.sin(g*u+.2)+.6*(np.cosh(k*v)-1)

def rmse(y,p):return float(np.sqrt(np.mean((y-p)**2)))

def range_map(raw, jac=False):
    """Radial bound used in PR #6, differentiable away from ties/active-set changes."""
    h=raw.reshape(2,2,W).copy(); J=np.eye(4*W) if jac else None
    for q in range(2):
        v=h[q].reshape(-1); lo=h[q].min(1).sum(); hi=h[q].max(1).sum()
        bound=max(-lo,hi)
        if bound>LIMIT:
            grad=np.zeros(P)
            if -lo>hi:
                grad[np.arange(2)*W+h[q].argmin(1)]=-1
            else:
                grad[np.arange(2)*W+h[q].argmax(1)]=1
            scale=LIMIT/bound
            if jac:J[q*P:(q+1)*P,q*P:(q+1)*P]=scale*(np.eye(P)-np.outer(v,grad)/bound)
            h[q]*=scale
    return h.reshape(-1),J

def bound(h):
    a=h.reshape(2,2,W);return float(np.maximum(-a.min(2).sum(1),a.max(2).sum(1)).max())

# Each hidden node has a null direction (adding a constant to one incoming
# edge and subtracting it from the other). Remove this exact degeneracy.
U=la.block_diag(*([la.null_space(np.r_[np.ones(W),-np.ones(W)][None,:])]*2))

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--phase', choices=('fit', 'eval'), required=True)
    pa.add_argument('--run-dir', type=Path, required=True)
    pa.add_argument('--out', type=Path, required=True)
    pa.add_argument('--seed', type=int, choices=SEEDS, required=True)
    pa.add_argument('--regime', choices=('matched', 'detuned'), required=True)
    pa.add_argument('--deadline-monotonic', type=float, required=True)
    pa.add_argument('--approval', type=Path)
    pa.add_argument('--seal-sha')
    pa.add_argument('--approval-sha')
    a = pa.parse_args()
    root = a.run_dir.resolve(strict=True)
    a.out = a.out.absolute()
    if not __debug__ or a.out != root / f'run_{a.seed}' or a.out.resolve() != a.out:
        raise RuntimeError('unexpected output path or assertions disabled')
    if (a.regime, a.seed) not in schedule():
        raise RuntimeError('job is not in the frozen schedule')
    check_time = lambda: check_deadline(a.phase, a.deadline_monotonic)
    check_time()
    if a.phase == 'fit':
        if any((a.approval, a.seal_sha, a.approval_sha)) or (root / 'seal.json').exists():
            raise RuntimeError('fit not allowed with an approval or after sealing')
        a.out.mkdir(exist_ok=False)
    else:
        if not a.seal_sha or not a.approval_sha:
            raise RuntimeError('evaluation requires pinned seal and approval digests')
        packet, seal_sha, approval_sha = eval_gate(root, a.approval, seal_sha=a.seal_sha,
                                             approval_sha=a.approval_sha, check=check_time)
        if any((a.out / f).exists() for f in ('results.json', 'coverage_results.json', 'regularization_results.json', 'eval-done.json')):
            raise RuntimeError('evaluation outputs already exist')
    sys.path.insert(0, str(REPO / 'src'))
    from minimal_kan.basis import Poly,LocalTrig,LocalHyp,MinimalSplineBasis
    from minimal_kan.nn import KAN,EdgeSpec
    import minimal_kan
    if not Path(minimal_kan.__file__).resolve().is_relative_to(REPO / 'src'):
        raise RuntimeError('minimal_kan imported from a different checkout')
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    def gen(i):
        fam,s=SPECS[i];return {'B':lambda:Poly(),'T':lambda:LocalTrig(s),'H':lambda:LocalHyp(s)}[fam]()
    bases=[MinimalSplineBasis.uniform(N,-1.,1.,gen(i)) for i in range(5)]
    def ev(i,t,deriv=0):return bases[i].dense(torch.from_numpy(np.ascontiguousarray(t)),deriv).numpy()
    t=np.linspace(-1,1,501);Dg=ev(0,t);linear=la.lstsq(Dg,t)[0]
    for i in range(5):
        b=ev(i,t);assert b.min()>=-1e-12 and np.max(np.abs(b.sum(1)-1))<1e-12
    jumps=[jump_matrix(b) for b in bases]
    def frame(i,t):
        fam,s=SPECS[i]
        return np.column_stack([np.ones_like(t), t if fam=='B' else (np.sin(s*t) if fam=='T' else np.sinh(s*t)), t*t if fam=='B' else (np.cos(s*t) if fam=='T' else np.cosh(s*t))])
    jump_checks=[validate_jump(b,lambda t,i=i:frame(i,t)) for i,b in enumerate(bases)]
    def design(x,spaces):return [np.column_stack([ev(spaces[2*q+p],x[:,p]) for p in range(2)]) for q in range(2)]
    def hidden(D,h):return np.column_stack([D[q]@h.reshape(2,P)[q] for q in range(2)])
    def outmat(z,pair,deriv=0):
        return np.column_stack([output_block(ev, i, z[:,q], deriv) for q,i in enumerate(pair)])
    def init(alpha):
        c,s=math.cos(alpha),math.sin(alpha);return U.T@(np.array([c,s,-s,c])[:,None]/(c+s)*linear).ravel()
    xt,xv=points(512,a.seed),points(512,a.seed+100);yt,yv=target(xt,a.regime),target(xv,a.regime);n=len(yt)
    D,Dv=design(xt,[0]*4),design(xv,[0]*4)
    Rg=math.sqrt(n*RIDGE)*np.eye(P);Y=np.r_[yt,np.zeros(P)]
    S=la.block_diag(*([np.diff(np.eye(W),n=2,axis=0)]*4))*math.sqrt(n*SMOOTH)
    def linear_fit(h,pair,D):
        z=hidden(D,h);A=np.vstack((outmat(z,pair),Rg));Q,R=la.qr(A,mode='economic',check_finite=False);c=la.solve_triangular(R,Q.T@Y,check_finite=False)
        return A,Q,R,c,z,A@c-Y
    def rotation_fit(pair):
        def score(alpha):
            check_time()
            h,_=range_map(U@init(alpha));_,_,_,_,_,r=linear_fit(h,pair,D);return float(r@r)
        vals=[score(x) for x in ANGLES];j=int(np.argmin(vals));opt=minimize_scalar(score,bounds=(ANGLES[max(0,j-1)],ANGLES[min(16,j+1)]),method='bounded',options={'xatol':1e-10});return float(opt.x if opt.fun<vals[j] else ANGLES[j])
    if a.phase == 'fit':
        fit = SeriesFit(a.out, U, W, n, RAW_RIDGE, S, yt, yv, design, hidden,
                        linear_fit, outmat, rmse, init, xt, xv, check_time)
        dump(a.out/'protocol.json',dict(status='fixed prospective protocol',seed=a.seed,target=a.regime, target_parameters={'matched':[2,1,4,3],'detuned':[2.3,1.2,3.4,2.7]}[a.regime],sizes=[512,512,4096],hidden='initial B2, then single sweep of independent substitutions on four edges; affine range constraints; radial retreat at initialization only',dictionary=NAMES,output_ridge=RIDGE,hidden_second_difference_penalty=SMOOTH,raw_coordinate_ridge=RAW_RIDGE,hidden_gauge="orthogonal complement of two constant cancellation directions",max_nfev=MAX_NFEV,solver='SLSQP',ftol=1e-12,initial='pair-specific training-only rotation grid/refinement',common_budget='5 diagonal pairs, each rotation start plus 4 fixed-angle starts; same cap of 25 fits; actual evaluations reported',selection='first minimum over feasible trial points; test only after all selections sealed and approved', stage2='16 extra fits per mode; fixed output; incumbent retained',stage3='25 additional fits per mode; 5 stage2 snapshots; independent pair-specific fixed-hidden screening of 5 starts, common 5 diagonal pairs x5 snapshots, frozen output 5 snapshots x5 perturbations; incumbent retained'))
        started=time.perf_counter();cands=[];extra=[]
        for pair in product(range(5),repeat=2):
            alpha=rotation_fit(pair);r=fit(pair,alpha,'rotation');cands.append(r)
            print('fit',a.seed,pair,r['val'],r['nfev'],flush=True)
        for i in range(5):
            for j,alpha in enumerate(RESTARTS):extra.append(fit((i,i),float(alpha),f'restart{j}'))
        common=[r for r in cands if r['pair'][0]==r['pair'][1]]
        selections={
            'B2':min([r for r in common+extra if r['pair']==[0,0]],key=lambda x:x['val']),
            'common':min(common,key=lambda x:x['val']),
            'common_budget':min(common+extra,key=lambda x:x['val']),
            'independent':min(cands,key=lambda x:x['val'])}
        # Each candidate projects the current edge function, rather than using target information.
        # All three stage-2 variants have the same 16-fit cap and per-fit evaluation limit.
        def stage2(inc, adaptive, salt):
            trace=[]; snapshots=[inc]; rng=np.random.default_rng(a.seed+salt)
            for edge in range(4):
                old=inc; alternatives=[]
                for j in range(4):
                    spaces=old['spaces'].copy(); h=np.array(old['h']).reshape(4,W)
                    if adaptive:
                        family=[i for i in range(5) if i!=spaces[edge]][j]
                        h[edge]=la.lstsq(ev(family,t),ev(spaces[edge],t)@h[edge],lapack_driver='gelsd')[0]
                        spaces[edge]=family; raw=U.T@h.ravel()
                    else:
                        raw=U.T@h.ravel()+[0.,.015,.03,.06][j]*rng.normal(size=U.shape[1])
                    r=fit(tuple(old['pair']),old['alpha'],f'adapt{edge}_{j}' if adaptive else f'polish{edge}_{j}',tuple(spaces),raw)
                    alternatives.append(r)
                inc=min([old]+alternatives,key=lambda r:r['val']);trace.extend(alternatives);snapshots.append(inc)
                print('stage2',a.seed,adaptive,salt,edge,inc['spaces'],inc['val'],flush=True)
            return inc,trace,snapshots
        selections['adaptive_all'],adapt,adapt_snap=stage2(selections['independent'],True,7000)
        selections['fixed_hidden_budget'],polish,polish_snap=stage2(selections['independent'],False,7000)
        selections['adaptive_common_output'],comadapt,common_snap=stage2(selections['common_budget'],True,8000)
        # Stage 3: reopen the output-space choice, using the five incumbent
        # states from stage 2. All controls receive 25 additional nonlinear fits.
        # Independent output: for each pair, screen the five snapshots with a
        # fixed-hidden ridge LS solve, then optimize from the best validation start.
        # Common output: all five diagonal pairs from all five snapshots.
        # Frozen output: each of the five snapshots and five fixed perturbations.
        def stage3(snaps,mode,salt):
            inc=snaps[-1];trace=[];screen=[];rng=np.random.default_rng(a.seed+salt)
            def warm(pair,state,idx):
                h=np.array(state['h']);sp=state['spaces'];Dt=design(xt,sp);Dv0=design(xv,sp)
                _,_,_,c,_,_=linear_fit(h,pair,Dt)
                return dict(pair=list(pair),snapshot=idx,val=rmse(yv,outmat(hidden(Dv0,h),pair)@c))
            if mode=='independent':
                for pair in product(range(5),repeat=2):
                    scores=[warm(pair,r,j) for j,r in enumerate(snaps)];screen.extend(scores)
                    j=min(scores,key=lambda r:r['val'])['snapshot'];r=snaps[j]
                    trace.append(fit(pair,r['alpha'],f'revisit_{pair[0]}_{pair[1]}_s{j}',tuple(r['spaces']),U.T@np.asarray(r['h'])))
            elif mode=='common':
                for i in range(5):
                    for j,r in enumerate(snaps):
                        trace.append(fit((i,i),r['alpha'],f'revisit_{i}_{i}_s{j}',tuple(r['spaces']),U.T@np.asarray(r['h'])))
            elif mode=='frozen_output':
                for j,r in enumerate(snaps):
                    for k,scale in enumerate((0.,.005,.015,.03,.06)):
                        raw=U.T@np.asarray(r['h'])+scale*rng.normal(size=U.shape[1])
                        trace.append(fit(tuple(r['pair']),r['alpha'],f'revisit_frozen_s{j}_p{k}',tuple(r['spaces']),raw))
            else:raise ValueError(mode)
            best=min([inc]+trace,key=lambda r:r['val']);assert len(trace)==25
            print('stage3',a.seed,mode,best['spaces'],best['pair'],best['val'],flush=True)
            return best,trace,screen
        extra_traces={};screen_traces={}
        for name,snaps,mode,salt in [('alternating_all',adapt_snap,'independent',9000),('frozen_output_budget',adapt_snap,'frozen_output',9000),('alternating_fixed_hidden',polish_snap,'independent',9000),('alternating_common_output',common_snap,'common',9100)]:
            selections[name],extra_traces[name],screen_traces[name]=stage3(snaps,mode,salt)
        dump(a.out/'candidates_before_test.json',{'pairs':cands,'common_restarts':extra,'adaptive_all':adapt,'fixed_hidden_budget':polish,'adaptive_common_output':comadapt,**extra_traces})
        dump(a.out/'screen_before_test.json',screen_traces)
        dump(a.out/'selected_before_test.json',selections)
        # Additional validation-selected output-only paths with the original hidden state.
        reg_selections={};reg_traces={}
        for mode,r in selections.items():
            h=np.array(r['h']);spaces=r['spaces'];pair=r['pair'];A=outmat(hidden(design(xt,spaces),h),pair);Av=outmat(hidden(design(xv,spaces),h),pair)
            reg_selections[mode],reg_traces[mode]=path(A,yt,Av,yv,pair,jumps,RIDGE,r['c'])
        dump(a.out/'regularization_before_test.json',dict(weights=list(WEIGHTS),jump_checks=jump_checks,selected=reg_selections,trace=reg_traces))
        # Fixed unlabeled probes in the input domain. Select before creating test data.
        xp=probes(); coverage_selected={}; coverage_traces={}; coverage_meta={}
        for mode,r in selections.items():
            h=np.array(r['h']);sp=r['spaces'];pair=r['pair'];zt,zv,zp=[hidden(design(x,sp),h) for x in (xt,xv,xp)]
            A,Av,Ap=[outmat(z,pair) for z in (zt,zv,zp)]
            coverage_selected[mode],coverage_traces[mode],coverage_meta[mode]=coverage_path(A,yt,Av,yv,Ap,zt,zv,zp,pair,jumps,RIDGE,reg_traces[mode])
        dump(a.out/'coverage_before_test.json',dict(selected=coverage_selected,trace=coverage_traces,metadata=coverage_meta))
        total_probes = fit.save()
        check_time()
        dump(a.out/'fit-done.json', dict(seed=a.seed, regime=a.regime, fit_count=193,
             probes=total_probes, seconds=time.perf_counter()-started,
             entrypoint_sha256=sha(Path(__file__))))
        return

    def load_fit(name):
        return load(a.out / name, packet['files'][f'run_{a.seed}/{name}'])

    fit_done = load_fit('fit-done.json')
    if (fit_done['seed'], fit_done['regime']) != (a.seed, a.regime):
        raise RuntimeError('saved selection belongs to a different job')
    selections = load_fit('selected_before_test.json')
    reg_selections = load_fit('regularization_before_test.json')['selected']
    coverage_selected = load_fit('coverage_before_test.json')['selected']
    candidates = load_fit('candidates_before_test.json')
    screen_traces = load_fit('screen_before_test.json')
    cands, extra = candidates['pairs'], candidates['common_restarts']
    common = [r for r in cands if r['pair'][0] == r['pair'][1]]
    adapt, polish, comadapt = (candidates[k] for k in
        ('adaptive_all', 'fixed_hidden_budget', 'adaptive_common_output'))
    extra_traces = {k: candidates[k] for k in screen_traces}
    check_time()
    xe=points(4096,a.seed+200);ye=target(xe,a.regime);rows=[];reg_rows=[];coverage_rows=[]
    for mode,r in selections.items():
        check_time()
        pair=r['pair'];spaces=r['spaces'];h=np.array(r['h']);c=np.array(r['c']);z=hidden(design(xe,spaces),h);pred=outmat(z,pair)@c
        first=[[EdgeSpec(gen(spaces[2*q+p]),n=N,a=-1.,b=1.) for p in range(2)] for q in range(2)];last=[EdgeSpec(gen(i),n=N,a=-1.,b=1.) for i in pair];net=KAN([2,2,1],[first,last],base=None,share_basis=False)
        with torch.no_grad():
            for q,p in product(range(2),repeat=2):
                g,j=net.layers[0].edge_slot(q,p);net.layers[0].params[g][j].copy_(torch.from_numpy(h.reshape(4,W)[2*q+p]))
            for p in range(2):
                g,j=net.layers[1].edge_slot(0,p);net.layers[1].params[g][j].copy_(torch.from_numpy(c[p*W:(p+1)*W]))
            delta=float(np.max(np.abs(net(torch.from_numpy(xe)).numpy().ravel()-pred)))
            assert net.n_trainable()==72 and delta<1e-10,(mode,net.n_trainable(),delta)
        A=np.vstack((outmat(hidden(design(xt,spaces),h),pair),Rg));cs=la.lstsq(A,Y,lapack_driver='gelsd')[0];sd=float(np.max(np.abs(outmat(z,pair)@(c-cs))));assert sd<1e-10
        rows.append(dict(mode=mode,hidden_spaces=[NAMES[i] for i in spaces],spaces=[NAMES[i] for i in pair],val=r['val'],train=r['train'],test=rmse(ye,pred),range_bound=bound(h),clip=int(np.count_nonzero(np.abs(z)>1)),native_delta=delta,svd_delta=sd,selected_start=r['start']))
        # Evaluate only after both original and regularized selections are sealed.
        zt=hidden(design(xt,spaces),h);A=outmat(zt,pair);B=outmat(z,pair);outside=((z<zt.min(0))|(z>zt.max(0))).any(1)
        for kind in ('base',)+KINDS:
            reg={'weight':0.,'c':r['c'],'val':r['val'],'train':r['train']} if kind=='base' else reg_selections[mode][kind]
            coef=np.asarray(reg['c']);err=(B@coef-ye)**2
            if kind!='base':
                AA,YY=augmented(A,yt,RIDGE,matrix_for(pair,jumps,kind),reg['weight']);cs=la.lstsq(AA,YY,lapack_driver='gelsy')[0];ls_delta=float(np.max(np.abs(B@(cs-coef))));assert ls_delta<1e-9
                with torch.no_grad():
                    for p in range(2):
                        g,j=net.layers[1].edge_slot(0,p);net.layers[1].params[g][j].copy_(torch.from_numpy(coef[p*W:(p+1)*W]))
                    nd=float(np.max(np.abs(net(torch.from_numpy(xe)).numpy().ravel()-B@coef)));assert nd<1e-9
            else:ls_delta=sd;nd=delta
            reg_rows.append(dict(mode=mode,kind=kind,weight=reg['weight'],val=reg['val'],train=reg['train'],test=float(np.sqrt(err.mean())),outside_count=int(outside.sum()),outside_squared_error=float(err[outside].sum()),total_squared_error=float(err.sum()),max_abs_error=float(np.sqrt(err.max())),native_delta=nd,independent_ls_delta=ls_delta,clip=int(np.count_nonzero(np.abs(z)>1))))
        for kind in KINDS:
            reg=coverage_selected[mode][kind];coef=np.array(reg['c']);err=(B@coef-ye)**2
            AA,YY=augmented(A,yt,RIDGE,matrix_for(pair,jumps,kind),reg['weight']);cs=la.lstsq(AA,YY,lapack_driver='gelsy')[0];ls_delta=float(np.max(np.abs(B@(cs-coef))));assert ls_delta<1e-9
            with torch.no_grad():
                for p in range(2):
                    g,j=net.layers[1].edge_slot(0,p);net.layers[1].params[g][j].copy_(torch.from_numpy(coef[p*W:(p+1)*W]))
                nd=float(np.max(np.abs(net(torch.from_numpy(xe)).numpy().ravel()-B@coef)));assert nd<1e-9
            coverage_rows.append(dict(mode=mode,kind=kind,weight=reg['weight'],val=reg['val'],score=reg['score'],correction=reg['correction'],train=reg['train'],test=float(np.sqrt(err.mean())),outside_count=int(outside.sum()),outside_squared_error=float(err[outside].sum()),total_squared_error=float(err.sum()),max_abs_error=float(np.sqrt(err.max())),native_delta=nd,independent_ls_delta=ls_delta,clip=int(np.count_nonzero(np.abs(z)>1))))
    dump(a.out/'coverage_results.json',dict(seed=a.seed,regime=a.regime,rows=coverage_rows))
    dump(a.out/'regularization_results.json',dict(seed=a.seed,regime=a.regime,rows=reg_rows))
    dump(a.out/'results.json',dict(seed=a.seed,regime=a.regime,rows=rows,independent_nfev=sum(r['nfev'] for r in cands),common_budget_nfev=sum(r['nfev'] for r in common+extra),stage2_nfev={name:sum(r['nfev'] for r in rr) for name,rr in [('adaptive_all',adapt),('fixed_hidden_budget',polish),('adaptive_common_output',comadapt)]},stage3_nfev={k:sum(r['nfev'] for r in rr) for k,rr in extra_traces.items()},stage3_calls={k:sum(r['calls'] for r in rr) for k,rr in extra_traces.items()},stage3_screen_ls={k:len(rr) for k,rr in screen_traces.items()},max_jac_error=None,seconds=fit_done['seconds']))
    check_time()
    dump(a.out/'eval-done.json', dict(seed=a.seed, regime=a.regime, seal_sha256=seal_sha,
             approval_sha256=approval_sha, files={name: sha(a.out / name) for name in FINAL}))
    print(json.dumps(rows,indent=2),flush=True)
if __name__=='__main__':main()
