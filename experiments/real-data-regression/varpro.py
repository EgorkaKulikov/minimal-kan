"""Generalization of adaptive-multilayer/nonlinear/run.py to [d,m,1].
Uses native minimal_kan basis; no change to library. CPU float64.
"""
import math
import time
import numpy as np
import scipy.linalg as la
from scipy.optimize import least_squares
import torch
from minimal_kan.basis import Poly, LocalTrig, LocalHyp, MinimalSplineBasis
from minimal_kan.nn import KAN, EdgeSpec

SPECS = ('B', 'T2', 'T4', 'H1', 'H3')
RIDGE, SMOOTH, RAW_RIDGE, LIMIT = 1e-9, 1e-7, 1e-9, .99
WEIGHTS = (0., 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def generator(s):
    if s == 'B':
        return Poly()
    if s.startswith('T'):
        return LocalTrig(float(s[1:]))
    if s.startswith('H'):
        return LocalHyp(float(s[1:]))
    raise ValueError(s)


def rmse(y, p):
    return float(np.sqrt(np.mean((y-p)**2)))


class Geometry:
    def __init__(self, d, m, n, specs=SPECS):
        self.d, self.m, self.n, self.w = d, m, n, n+2
        w = self.w
        self.p, self.o, self.k = d*w, m*w, m*d*w
        self.bases = {}
        self.jumps = {}
        self.t = np.linspace(-1, 1, 501)
        for s in specs:
            if s.startswith('T') and not 0 < float(s[1:])*2/n < np.pi:
                raise ValueError('trigonometric nonnegativity condition')
            b = MinimalSplineBasis.uniform(n, -1., 1., generator(s))
            self.bases[s] = b
            a = self.ev(s, self.t)
            assert a.min() >= -1e-12 and np.max(np.abs(a.sum(1)-1)) < 1e-12
            k = torch.arange(1, n)
            t = b.x[1:-1]
            j = ((2/n)**2*(b.scatter(k,b.eval_on(t,k,2))-b.scatter(k-1,b.eval_on(t,k-1,2)))).numpy()
            assert np.linalg.matrix_rank(j) == n-1
            frame = b.gen.phi(torch.from_numpy(self.t)).numpy()
            f = la.lstsq(a, frame, lapack_driver='gelsd')[0]
            assert np.max(np.abs(j@f)) < 1e-9
            self.jumps[s] = j
        # d-1 exact constant-transfer directions per hidden node.
        g = np.zeros((d-1, self.p))
        for i in range(d-1):
            g[i,i*w:(i+1)*w] = 1
            g[i,-w:] = -1
        u = la.null_space(g) if d > 1 else np.eye(w)
        self.U = la.block_diag(*([u]*m))
        self.S = la.block_diag(*([np.diff(np.eye(w), n=2, axis=0)]*(m*d)))

    def ev(self,s,t,deriv=0):
        return self.bases[s].dense(torch.from_numpy(np.ascontiguousarray(t,dtype=np.float64)),deriv).numpy()

    def bound(self,h):
        a = np.asarray(h).reshape(self.m,self.d,self.w)
        return float(np.maximum(-a.min(2).sum(1),a.max(2).sum(1)).max())

    def range_map(self, raw, jac=False):
        a = np.asarray(raw).reshape(self.m,self.d,self.w).copy()
        M = np.eye(self.k) if jac else None
        for q in range(self.m):
            block = a[q]; v = block.ravel(); lo = block.min(1).sum(); hi = block.max(1).sum()
            b = max(-lo,hi)
            if b > LIMIT:
                if jac:
                    grad = np.zeros(self.p)
                    grad[np.arange(self.d)*self.w+(block.argmin(1) if -lo>hi else block.argmax(1))] = -1 if -lo>hi else 1
                    M[q*self.p:(q+1)*self.p,q*self.p:(q+1)*self.p] = (LIMIT/b)*(np.eye(self.p)-np.outer(v,grad)/b)
                block *= LIMIT/b
        return a.ravel(), M

    def design(self,x,spaces):
        cache = {(p,s):self.ev(s,x[:,p]) for p in range(self.d) for s in set(spaces[q*self.d+p] for q in range(self.m))}
        return [np.column_stack([cache[p,spaces[q*self.d+p]] for p in range(self.d)]) for q in range(self.m)]

    def hidden(self,D,h):
        return np.column_stack([D[q]@h[q*self.p:(q+1)*self.p] for q in range(self.m)])

    def outmat(self,z,pair,deriv=0):
        assert np.max(np.abs(z)) <= LIMIT+1e-10
        return np.column_stack([self.ev(s,z[:,q],deriv) for q,s in enumerate(pair)])

    def init(self,spaces, directions):
        directions = np.asarray(directions).reshape(self.m,self.d)
        directions = .85*directions/np.maximum(np.abs(directions).sum(1,keepdims=True),1e-15)
        h = np.concatenate([la.lstsq(self.ev(s,self.t), directions.ravel()[i]*self.t,lapack_driver='gelsd')[0] for i,s in enumerate(spaces)])
        return self.U.T@h

    def switch(self,state,spaces):
        h = np.asarray(state['h']).reshape(-1,self.w).copy()
        for i,(old,new) in enumerate(zip(state['spaces'],spaces)):
            if old!=new:
                h[i] = la.lstsq(self.ev(new,self.t),self.ev(old,self.t)@h[i],lapack_driver='gelsd')[0]
        return self.U.T@h.ravel()

    def predict(self,x,state):
        z = self.hidden(self.design(x,state['spaces']),np.asarray(state['h']))
        return self.outmat(z,state['pair'])@np.asarray(state['c']), z

    def native(self,x,state):
        specs = lambda s: EdgeSpec(generator(s),n=self.n,a=-1.,b=1.)
        first = [[specs(state['spaces'][q*self.d+p]) for p in range(self.d)] for q in range(self.m)]
        last = [specs(s) for s in state['pair']]
        net = KAN([self.d,self.m,1],[first,last],base=None,share_basis=False)
        with torch.no_grad():
            for q in range(self.m):
                for p in range(self.d):
                    g,j = net.layers[0].edge_slot(q,p)
                    net.layers[0].params[g][j].copy_(torch.as_tensor(state['h']).reshape(self.m,self.d,self.w)[q,p])
            for p in range(self.m):
                g,j = net.layers[1].edge_slot(0,p)
                net.layers[1].params[g][j].copy_(torch.as_tensor(state['c']).reshape(self.m,self.w)[p])
            y = net(torch.from_numpy(np.asarray(x,dtype=np.float64))).numpy().ravel()
        assert net.n_spline_coefficients() == self.k+self.o
        return y


class Problem:
    """Train-only reduced residual; validation is used only for checkpoint selection."""
    def __init__(self,g,xt,yt,xv,yv,spaces,pair):
        self.g,self.xt,self.yt,self.xv,self.yv = g,xt,yt,xv,yv
        self.spaces,self.pair = tuple(spaces),tuple(pair)
        self.D,self.Dv = g.design(xt,spaces),g.design(xv,spaces)
        self.n = len(yt)
        self.Rg = math.sqrt(self.n*RIDGE)*np.eye(g.o)
        self.Y = np.r_[yt,np.zeros(g.o)]
        self.S = math.sqrt(self.n*SMOOTH)*g.S
        self.raw_penalty = math.sqrt(self.n*RAW_RIDGE)
        self.cache = {}; self.best = None; self.calls = self.jcalls = 0

    def calc(self,raw):
        if 'raw' in self.cache and np.array_equal(raw,self.cache['raw']):return
        self.calls += 1
        g = self.g
        h,M = g.range_map(g.U@raw,True); M = M@g.U
        z = g.hidden(self.D,h)
        A = np.vstack((g.outmat(z,self.pair),self.Rg))
        Q,R = la.qr(A,mode='economic',check_finite=False)
        c = la.solve_triangular(R,Q.T@self.Y,check_finite=False)
        r = A@c-self.Y
        val = rmse(self.yv,g.outmat(g.hidden(self.Dv,h),self.pair)@c)
        if self.best is None or val<self.best['val']:
            self.best = dict(spaces=list(self.spaces),pair=list(self.pair),h=h.tolist(),c=c.tolist(),raw=raw.tolist(),val=val,train=rmse(self.yt,A[:self.n]@c),eval=self.calls,bound=g.bound(h))
        self.cache = dict(raw=raw.copy(),h=h,M=M,z=z,A=A,Q=Q,R=R,c=c,r=r,res=np.r_[r,self.S@h,self.raw_penalty*raw])

    def fun(self,raw):
        self.calc(raw)
        return self.cache['res']

    def jac(self,raw):
        self.jcalls += 1
        self.calc(raw)
        g,n = self.g,self.n
        Q,R,c,z,r,M = (self.cache[k] for k in ('Q','R','c','z','r','M'))
        dB = g.outmat(z,self.pair,1)
        V = np.zeros((n+g.o,g.k)); Z = np.zeros((g.o,g.k))
        for q in range(g.m):
            o = slice(q*g.w,(q+1)*g.w); p = slice(q*g.p,(q+1)*g.p)
            b = dB[:,o]; V[:n,p] = (b@c[o])[:,None]*self.D[q]
            Z[o,p] = (b.T*r[:n])@self.D[q]
        J = V-Q@(Q.T@V)-Q@la.solve_triangular(R.T,Z,lower=True,check_finite=False)
        return np.vstack((np.vstack((J,self.S))@M,self.raw_penalty*np.eye(g.U.shape[1])))

    def fit(self,raw,max_nfev=70):
        self.best=None; self.calls=self.jcalls=0; self.cache={}
        start=time.perf_counter()
        opt=least_squares(self.fun,raw,jac=self.jac,method='trf',max_nfev=max_nfev,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        return dict(self.best,nfev=int(opt.nfev),njev=int(opt.njev),calls=self.calls,jcalls=self.jcalls,status=int(opt.status),seconds=time.perf_counter()-start)

    def refit(self,state):
        g=self.g; h=np.asarray(state['h']); z=g.hidden(self.D,h); zv=g.hidden(self.Dv,h)
        B=g.outmat(z,self.pair); Bv=g.outmat(zv,self.pair)
        J=la.block_diag(*(g.jumps[s] for s in self.pair))
        trace=[]
        for kind,D in [('jump',J),('ridge',np.eye(g.o))]:
            for weight in WEIGHTS:
                A=np.vstack([B,self.Rg,np.sqrt(self.n*weight)*D]); y=np.r_[self.Y,np.zeros(len(D))]
                c=la.lstsq(A,y,lapack_driver='gelsd')[0]
                trace.append(dict(kind=kind,weight=weight,c=c.tolist(),val=rmse(self.yv,Bv@c),train=rmse(self.yt,B@c)))
        return trace
