import sys, os, json, torch
sys.path.insert(0, os.path.abspath('experiments/grant_kan/T-ML-3'))
os.chdir('experiments/grant_kan/T-ML-3')
torch.set_num_threads(1)
import tml3_p6 as P
from torch.func import functional_call
jid=sys.argv[1]; epochs=int(sys.argv[2])
rows=[json.loads(l) for l in open('raw/p6-pilot-L1-scaled.jsonl')]
job=[r for r in rows if r['job']['id']==jid][0]['job']; a=job['args']
own, fam, s_star = P.R3.TARGETS[job['target']]
data=P.H.make_data(P.T.get_target(job['target']))
m=P.TwoLayerKAN(job['variant'], job['w'], int(a['n1']), int(a['n2']), float(a['domain2']), s_star if job['variant']==fam else None)
r=P.train_p6(m, data, job['seed'], epochs, 0, init_mode=a['init'])
x,y=data[0],data[1]
names=[n for n,_ in m.named_parameters()]; shapes=[p.shape for p in m.parameters()]
flat=torch.cat([p.detach().flatten() for p in m.parameters()])
def f(v):
    ps={}; i=0
    for n,s in zip(names,shapes):
        k=int(torch.tensor(s).prod()); ps[n]=v[i:i+k].view(s); i+=k
    return ((functional_call(m, ps, (x,)).squeeze(-1)-y)**2).mean()
g=torch.autograd.functional.jacobian(f, flat); Hm=torch.autograd.functional.hessian(f, flat)
ev=torch.linalg.eigvalsh(Hm)
print(json.dumps({'id':jid,'epochs':epochs,'rmse_train':r['rmse_train'],'gmax':float(g.abs().max()),'eig_min':float(ev[0]),'eig_max':float(ev[-1]),'n_neg_below_-1e-10':int((ev<-1e-10).sum()),'n_params':int(flat.numel())}))
