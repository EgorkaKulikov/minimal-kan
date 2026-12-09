import sys,json,math
import numpy as np
import torch
from minimal_kan.basis import Poly, LocalTrig, LocalHyp, ExpRates, MinimalSplineBasis
from pathlib import Path

def gen(s):
    if s=='B':return Poly()
    if s.startswith('T'):return LocalTrig(float(s[1:]))
    if s.startswith('H'):return LocalHyp(float(s[1:]))
    if s=='EP-':return ExpRates(-.5,-2.)
    if s=='EP+':return ExpRates(.5,2.)
    raise ValueError(s)

def fingerprint(a,scale):
    h=2166136261
    for c in ','.join(str(math.floor(float(x)*scale+.5)) for x in a):
        h=((h^ord(c))*16777619)&0xffffffff
    return f'{h:08x}'

def main():
    torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
    f=json.loads(Path(sys.argv[1]).read_text());results=[]
    for g in f['groups']:
        n=g['n'];values=[];minv=1;part=0;maxnull=0
        for s in g['spaces']:
            b=MinimalSplineBasis.uniform(n,-1.,1.,gen(s));A=b.dense(torch.tensor(f['points'])).numpy();t=b.x[1:-1];k=torch.arange(1,n);J=((2/n)**2*(b.scatter(k,b.eval_on(t,k,2))-b.scatter(k-1,b.eval_on(t,k-1,2)))).numpy();values.extend(A.ravel());values.extend(J.ravel());minv=min(minv,float(A.min()));part=max(part,float(np.max(abs(A.sum(1)-1))));assert np.linalg.matrix_rank(J)==n-1
            t=torch.linspace(-1,1,101);C=np.linalg.lstsq(b.dense(t).numpy(),b.gen.phi(t).numpy(),rcond=None)[0];maxnull=max(maxnull,float(np.max(abs(J@C))))
        h=fingerprint(values,f['scale']);r=dict(n=n,spaces=len(g['spaces']),values=len(values),expected=g['hash'],observed=h,matched=h==g['hash'],min_basis=minv,partition_error=part,max_generator_jump=maxnull);results.append(r);assert r['matched'],r
    out=dict(status='passed',results=results);print(json.dumps(out,indent=2));Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
