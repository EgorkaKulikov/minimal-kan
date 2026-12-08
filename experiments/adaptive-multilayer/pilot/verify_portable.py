"""Independent cross-platform numerical replay and fresh-fit checks; does not modify repo."""
from pathlib import Path
import argparse, json, math, sys, time, hashlib
import numpy as np
import torch

def read(p): return json.loads(p.read_text())
def dump(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False))
def rmse(y,p): return float(torch.sqrt(torch.mean((y-p)**2)))
def rel(y,p): return float(torch.linalg.vector_norm(y-p)/torch.linalg.vector_norm(y))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--fresh',action='store_true');a=parser.parse_args()
    root=a.repo.resolve(); out=a.out;out.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(root/'src'),str(root/'bench/src')]
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    from minimal_kan_bench.suites.approx_e._md_fit import make_kan
    from minimal_kan_bench.suites.approx_e import _targets as targets
    from minimal_kan_bench.suites.layers_e import _edges as edges
    from minimal_kan_bench.suites.layers_e._targets import make_targets
    p=root/'experiments/structure-classes/paper-validation80';cfg=read(p/'config.json'); saved=read(p/'reference/result.json'); states=torch.load(p/'reference/selected-states.pt',weights_only=True,map_location='cpu'); data=np.load(p/'reference/arrays.npz',allow_pickle=False)
    x={k:torch.from_numpy(data['x_test_reserved' if k=='test' else 'x_'+k]) for k in ('train','val','test')}
    g=torch.Generator().manual_seed(cfg['data_seed'])
    originals={k:torch.rand(cfg['n_'+k],2,generator=g) for k in ('train','test','val')}
    for k in originals: torch.testing.assert_close(2*originals[k]-1,x[k],atol=0,rtol=0)
    ys={};ydiff=0.
    for name in cfg['targets']:
        structure,matched=targets.META_MD[name]; f=targets.ETarget(name,targets.SPECS_MD[name],norm=cfg['normalization'],structure=structure,matched=matched)
        ys[name]={k:torch.from_numpy(data[f'{name}_y_{k}']) for k in x}
        for k in x:
            y=f(originals[k]);ydiff=max(ydiff,float((y-ys[name][k]).abs().max()));torch.testing.assert_close(y,ys[name][k],atol=5e-15,rtol=1e-13)
    err=[]; identities=read(p/'reference/tensor-identities.json')
    with torch.no_grad():
        for i,r in enumerate(saved['rows']):
            cell=r['cell'];state=states[str(i)]; h=hashlib.sha256()
            for name,v in sorted(state.items()):
                arr=v.detach().cpu().contiguous().numpy();h.update(json.dumps([name,str(arr.dtype),list(arr.shape)]).encode());h.update(arr.tobytes())
            assert h.hexdigest()==identities[i]['state_dict_sha256']
            model=make_kan(cell['params'],cfg['widths'],cfg['n'],sigma_c=cfg['sigma_c']);model.load_state_dict(state,strict=True)
            assert sum(q.numel() for q in model.parameters() if q.requires_grad)==72
            j=int(np.argmin(data['validation_errors'][i]));assert int(data['validation_epochs'][j])==r['selected_epoch']
            v=rmse(ys[cell['target']]['val'],model(x['val']).squeeze(-1));pr=model(x['test']).squeeze(-1);t=rmse(ys[cell['target']]['test'],pr);li=float((ys[cell['target']]['test']-pr).abs().max())
            ds=[abs(v-r['validation_rmse']),abs(t-r['test_rmse']),abs(li-r['test_linf'])];assert max(ds)<1e-12,(i,ds);err.append(max(ds))
    summary={'environment':{'torch':torch.__version__,'numpy':np.__version__},'replay80':{'cells':len(err),'max_metric_abs_delta':max(err),'max_regenerated_target_abs_delta':ydiff,'all_tensor_hashes_match':True,'all_validation_argmins_match':True}}
    p2=root/'experiments/heterogeneous-edges/paper-n20-validation';cfg2=read(p2/'config.json');s2=read(p2/'reference/scan.json');d=np.load(p2/'reference/arrays.npz',allow_pickle=False);f=make_targets()['mix2'];x2={k:torch.from_numpy(d['x_'+k]) for k in ('fit','validation','test')};y2={k:torch.from_numpy(d['y_'+k]) for k in x2}; yd=0.
    for k,seed in zip(x2,cfg2['seeds']):
        torch.testing.assert_close(x2[k],edges.sample(2,len(x2[k]),seed),atol=0,rtol=0);yd=max(yd,float((f(x2[k])-y2[k]).abs().max()));torch.testing.assert_close(f(x2[k]),y2[k],atol=5e-15,rtol=1e-13)
    replay=[]; refit=[]; coefs=[]
    with torch.no_grad():
        for i,r in enumerate(s2['rows']):
            specs=[tuple(s) for s in r['specs']]; A,ok,n=edges.design(specs,cfg2['n'],x2['validation']);assert ok and n==44
            replay.append(rel(y2['validation'],A@torch.from_numpy(d['coefficients'][i])))
            Af,ok,n=edges.design(specs,cfg2['n'],x2['fit']); c=torch.linalg.lstsq(Af,y2['fit'][:,None],driver='gelsd').solution[:,0];coefs.append(c);refit.append(rel(y2['validation'],A@c))
    dr=max(abs(e-r['validation_rel_l2']) for e,r in zip(replay,s2['rows'])); assert dr<1e-12
    def select(v): return {'common':min(range(0,81,10),key=lambda i:v[i]),'independent':int(np.argmin(v))}
    assert select(replay)==select(refit)==s2['selected_indices']
    entries={}
    for kind,i in select(refit).items():
        A,ok,n=edges.design([tuple(s) for s in s2['rows'][i]['specs']],cfg2['n'],x2['test']); e=rel(y2['test'],A@coefs[i]);old=rel(y2['test'],A@torch.from_numpy(d['coefficients'][i]));entries[kind]={'specs':s2['rows'][i]['specs'],'fresh_test_rel_l2':e,'replay_test_rel_l2':old,'reference_test_rel_l2':s2['evaluation'][kind]['test_rel_l2']}; assert abs(old-entries[kind]['reference_test_rel_l2'])<1e-12
    summary['n20']={'candidates':81,'max_replay_validation_abs_delta':dr,'max_regenerated_target_abs_delta':yd,'selected':entries};dump(out/'portable_verification.json',summary);print(json.dumps(summary,indent=2),flush=True)
    if a.fresh:
        sys.path.insert(0,str(p));from train_cell import train_cell
        # use exact stored training and validation observations, original function and training loop.
        selections=[]
        for r in saved['rows'][:8]:
            cell=r['cell']; name=cell['target'];sub=out/f'fresh_cell_{cell["index"]}'; info=train_cell(cfg,cell,sub,{'x_train':x['train'],'x_val':x['val'],'y_train':ys[name]['train'],'y_val':ys[name]['val']},make_kan);selections.append((r,info,sub));print('FRESH TRAINED',cell['index'],cell['target'],cell['variant'],info['validation_rmse'],flush=True)
        dump(out/'fresh_selection_seal.json',[info for _,info,_ in selections]);rows=[]
        for r,info,sub in selections:
            cell=r['cell'];model=make_kan(cell['params'],cfg['widths'],cfg['n'],sigma_c=cfg['sigma_c']);model.load_state_dict(torch.load(sub/'selected-state.pt',weights_only=True)['state_dict'])
            with torch.no_grad(): e=rmse(ys[cell['target']]['test'],model(x['test']).squeeze(-1))
            rows.append({'cell':cell,'test_rmse':e,'reference_test_rmse':r['test_rmse'],'selected_epoch':info['selected_epoch'],'reference_epoch':r['selected_epoch'],'delta':e-r['test_rmse']})
        dump(out/'fresh_training.json',rows);print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
