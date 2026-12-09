import sys,json
from pathlib import Path
import torch,numpy as np
from native_basis_check import gen
from minimal_kan.nn import KAN,EdgeSpec

def main():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    f=json.loads(Path(sys.argv[1]).read_text());results=[]
    for r in f['states']:
        n=r['n'];sp=r['sp'];d=len(sp);w=n+2;c=np.asarray(r['coef']);net=KAN([d,1],[[EdgeSpec(gen(s),n=n,a=-1,b=1) for s in sp]],base=None,share_basis=False)
        with torch.no_grad():
            for j,s in enumerate(sp):
                g,i=net.layers[0].edge_slot(0,j);net.layers[0].params[g][i].copy_(torch.from_numpy(c[j*w:(j+1)*w]))
            x=np.clip(np.array([[-1,-.8,-.3,.1,.6,1]]).T+((np.arange(d)%3)-1)*.11,-1,1);y=net(torch.from_numpy(x)).numpy().ravel()
        assert net.n_spline_coefficients()==len(c)
        err=float(np.max(abs(y-np.asarray(r['y']))));assert err<1e-10,err
        results.append(dict(dataset=r['d'],n=n,arm=r['arm'],probe_count=len(y),max_error=err))
    out=dict(status='passed',results=results);print(json.dumps(out,indent=2));Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
