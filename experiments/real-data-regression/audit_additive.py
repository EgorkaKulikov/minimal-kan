"""Independently check the mirror diagnostic on local Concrete pilot rows.
This does not validate the original UCI bytes or repair its exact-group split.
"""
import argparse,json
from pathlib import Path
import numpy as np
import scipy.linalg as la
import torch
from varpro import Geometry,SPECS,rmse

p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
torch.set_default_dtype(torch.float64);torch.set_num_threads(1)
parts=[np.loadtxt(a.data/(s+'.csv'),delimiter=',') for s in ('train','validation','test')]
tr,va,te=parts;lo=tr[:,:-1].min(0);hi=tr[:,:-1].max(0);mu=tr[:,-1].mean();sd=tr[:,-1].std()
def xscale(x):return np.clip(np.where(hi>lo,2*(x-lo)/np.where(hi>lo,hi-lo,1)-1,0.),-1,1)
xt,xv,xe=[xscale(x[:,:-1]) for x in parts];yt,yv,ye=[(x[:,-1]-mu)/sd for x in parts];d=xt.shape[1];records=[]
expected={5:{'b2':9.113030900454985,'common':9.35015340446031,'independent':8.88959456701277,'trig_discrete':9.35015340446031},10:{'b2':10.605030478036293,'common':10.644913741258218,'independent':10.544435716989199,'trig_discrete':10.586998952883553}}
for n in [5,10]:
    g=Geometry(d,1,n);h=2/n;w=n+2
    t=np.linspace(-1,1,1003);k=np.clip(np.floor((t+1)/h).astype(int),0,n-1);u=np.clip(t-(-1+k*h),0,h)
    errs=[]
    for s in SPECS:
        def kernel(u):
            if s=='B':return u*u
            return (np.sin(float(s[1:])*u/2) if s.startswith('T') else np.sinh(float(s[1:])*u/2))**2
        l=kernel(h-u)/(2*kernel(h));r=kernel(u)/(2*kernel(h));z=np.zeros((len(t),w));z[np.arange(len(t)),k]=l;z[np.arange(len(t)),k+1]=1-l-r;z[np.arange(len(t)),k+2]=r
        errs.append(float(np.max(np.abs(z-g.ev(s,t)))))
    assert max(errs)<1e-12
    def fit(sp):
        A=g.design(xt,sp)[0];V=g.design(xv,sp)[0];out=[]
        for weight in (1e-6,1e-3,1e-1):
            c=la.lstsq(np.vstack([A,np.sqrt(len(yt)*weight)*np.eye(d*w)]),np.r_[yt,np.zeros(d*w)],lapack_driver='gelsd')[0]
            out.append(dict(sp=list(sp),weight=weight,c=c,val=rmse(yv,V@c)))
        return out
    def best(rr):return min(rr,key=lambda r:r['val'])
    common=[r for s in SPECS for r in fit([s]*d)];b2=best([r for r in common if r['sp'][0]=='B']);co=best(common);tg=best([r for r in common if r['sp'][0].startswith('T')]);inc=co;count=len(common)
    for j in range(d):
        old=inc;alts=[old]
        for s in SPECS:
            if s==old['sp'][j]:continue
            sp=old['sp'].copy();sp[j]=s;rs=fit(sp);alts.extend(rs);count+=len(rs)
        inc=best(alts)
    for name,r in [('b2',b2),('common',co),('trig_discrete',tg),('independent',inc)]:
        pred=g.design(xe,r['sp'])[0]@r['c'];err=rmse(ye,pred)*sd;delta=abs(err-expected[n][name]);assert delta<1e-8,(n,name,err,delta)
        records.append(dict(n=n,arm=name,spaces=r['sp'],rmse=err,mirror_rmse=expected[n][name],delta=delta,basis_delta=max(errs),fits=count))
a.out.write_text(json.dumps(records,indent=2)+'\n');print('max test discrepancy',max(r['delta'] for r in records),'max basis discrepancy',max(r['basis_delta'] for r in records))
