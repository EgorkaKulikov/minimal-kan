import sys, os, torch
sys.path.insert(0, os.path.abspath('experiments/grant_kan/T-ML-3'))
import tml3_p6 as P, gk_harness as H, gk_targets as T
data = H.make_data(T.get_target("sep2d_harm3"), n_train=200, n_test=300)
x,y=data[0],data[1]*1e-8
m = P.TwoLayerKAN("T", 2); m.init_random(1, mode="random-scaled")
with torch.no_grad(): m.layers[1].coef.mul_(1e-8)
m.zero_grad(); P._mse(m,x,y).backward()
g=torch.cat([p.grad.flatten() for p in m.parameters()]); print('gmax',float(g.abs().max()),'|g|2',float(g.norm()**2))
st={k:v.detach().clone() for k,v in m.state_dict().items()}
for tg,tc in [(1e-14,1e-16),(0.0,0.0)]:
    m.load_state_dict(st); n=[0]
    lb=torch.optim.LBFGS(m.parameters(), lr=1.0, max_iter=50, history_size=50, line_search_fn="strong_wolfe", tolerance_grad=tg, tolerance_change=tc)
    def cl():
        lb.zero_grad(); l=P._mse(m,x,y); n[0]+=1; l.backward(); return l
    l0=float(P._mse(m,x,y)); lb.step(cl); print('tol',tg,tc,'evals',n[0],'loss', l0,'->',float(P._mse(m,x,y)))
