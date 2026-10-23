"""ES5: sympy check of exact PDE solutions P1-P4 (plan experiment-plan-ES5.md, section 1)."""
import sympy as sp, random
x,y,t=sp.symbols('x y t',real=True)
ks,ms,es,om_s=sp.symbols('k m eps omega',positive=True)
pi=sp.pi; E=sp.exp; S=sp.sin; C=sp.cos; D=sp.diff
Rn=random.Random(0); out=[]; okall=True
def chk(tag,e,dom):
    global okall
    e=sp.sympify(e); s=sp.simplify(sp.expand_trig(sp.expand(e))); mx=sp.Integer(0)
    for _ in range(6):
        pt={v:dom[v][0]+sp.Rational(Rn.randint(0,10**6),10**6)*(dom[v][1]-dom[v][0]) for v in e.free_symbols}
        mx=max(mx,abs(sp.N(e.subs(pt),40)))
    ok=(s==0) or mx<sp.Float('1e-30'); okall=okall and ok
    out.append(f"{tag}: simplify->{'0' if s==0 else 'nonzero'}; max|num|={float(mx):.1e}; {'OK' if ok else 'FAIL'}")
# P1 heat u_t=u_xx, x in [0,pi], t in [0,1]
u=E(-ks**2*t)*S(ks*x); chk("P1 k symbolic: u_t-u_xx",D(u,t)-D(u,x,2),{x:(0,pi),t:(0,1),ks:(1,3)})
for k in (1,2,3):
    u=E(-k**2*t)*S(k*x); d={x:(0,pi),t:(0,1)}
    chk(f"P1 k={k}: u_t-u_xx",D(u,t)-D(u,x,2),d); chk(f"P1 k={k}: u(0,t)",u.subs(x,0),d)
    chk(f"P1 k={k}: u(pi,t)",u.subs(x,pi),d); chk(f"P1 k={k}: u(x,0)-sin(kx)",u.subs(t,0)-S(k*x),d)
    chk(f"P1 k={k}: gen t: e'+k^2e",D(E(-k**2*t),t)+k**2*E(-k**2*t),d)
# P2 Helmholtz u_xx+u_yy+u=f, f=(1-2m^2pi^2)u, [0,1]^2
u=S(ms*pi*x)*S(ms*pi*y); chk("P2 m symbolic: Lap u+u-f",D(u,x,2)+D(u,y,2)+u-(1-2*ms**2*pi**2)*u,{x:(0,1),y:(0,1),ms:(1,4)})
for m in (1,2,4):
    u=S(m*pi*x)*S(m*pi*y); f=(1-2*m**2*pi**2)*u; d={x:(0,1),y:(0,1)}
    chk(f"P2 m={m}: Lap u+u-f",D(u,x,2)+D(u,y,2)+u-f,d)
    for nm,b in (("u(0,y)",u.subs(x,0)),("u(1,y)",u.subs(x,1)),("u(x,0)",u.subs(y,0)),("u(x,1)",u.subs(y,1))): chk(f"P2 m={m}: {nm}",b,d)
# P3 -eps Lap u + u_x = f, f=eps pi^2 u, [0,1]^2
def g_(e): return (E(-(1-x)/e)-E(-1/e))/(1-E(-1/e))
u=g_(es)*S(pi*y); chk("P3 eps symbolic: -eps Lap u+u_x-f",-es*(D(u,x,2)+D(u,y,2))+D(u,x)-es*pi**2*u,{x:(0,1),y:(0,1),es:(sp.Rational(1,50),sp.Rational(1,10))})
for e in (sp.Rational(1,10),sp.Rational(1,20),sp.Rational(1,50)):
    g=g_(e); u=g*S(pi*y); d={x:(0,1),y:(0,1)}
    chk(f"P3 eps={e}: -eps Lap u+u_x-f",-e*(D(u,x,2)+D(u,y,2))+D(u,x)-e*pi**2*u,d)
    for nm,b in (("u(0,y)",u.subs(x,0)),("u(1,y)-sin(pi y)",u.subs(x,1)-S(pi*y)),("u(x,0)",u.subs(y,0)),("u(x,1)",u.subs(y,1))): chk(f"P3 eps={e}: {nm}",b,d)
    chk(f"P3 eps={e}: gen x: -eps g''+g'",-e*D(g,x,2)+D(g,x),d)
# P4 Stokes u_t=u_xx, u=e^{-kx}cos(om t-kx), k=sqrt(om/2), x in [0,2pi/k], t in [0,2pi/om]
k=sp.sqrt(om_s/2); u=E(-k*x)*C(om_s*t-k*x); chk("P4 omega symbolic: u_t-u_xx",D(u,t)-D(u,x,2),{x:(0,2),t:(0,2),om_s:(2,32)})
for om in (2,8,32):
    k=sp.sqrt(sp.Integer(om)/2); u=E(-k*x)*C(om*t-k*x); d={x:(0,2*pi/k),t:(0,2*pi/om)}
    f1=E(-k*x)*C(k*x); f2=E(-k*x)*S(k*x)
    chk(f"P4 om={om} (k={k}): u_t-u_xx",D(u,t)-D(u,x,2),d); chk(f"P4 om={om}: u(0,t)-cos(om t)",u.subs(x,0)-C(om*t),d)
    chk(f"P4 om={om}: u(2pi/k,t)-e^(-2pi)cos(om t)",u.subs(x,2*pi/k)-E(-2*pi)*C(om*t),d)
    chk(f"P4 om={om}: u(x,0)-e^(-kx)cos(kx)",u.subs(t,0)-f1,d)
    chk(f"P4 om={om}: R=2 split u-(f1 cos+f2 sin)",u-(f1*C(om*t)+f2*S(om*t)),d)
    chk(f"P4 om={om}: gen x: f''+2kf'+2k^2f (f1,f2)",(D(f1,x,2)+2*k*D(f1,x)+2*k**2*f1)**2+(D(f2,x,2)+2*k*D(f2,x)+2*k**2*f2)**2,d)
print("ES5 sympy check; sympy",sp.__version__,"; seed points random.Random(0), 6 points, 40 digits")
print("\n".join(out)); print("ALL_OK:",okall,"; checks:",len(out))
