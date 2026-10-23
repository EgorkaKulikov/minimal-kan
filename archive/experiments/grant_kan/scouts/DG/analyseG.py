import json, math
G=json.load(open('G.json')); Ps=[25,49,97,193,385]
def g(d,k): 
    v=d.get(str(k), d.get(k)) if isinstance(d,dict) else None
    return v
def best(*vs):
    vs=[v for v in vs if v is not None and math.isfinite(v)]; return min(vs) if vs else None
def peps(E,eps):
    for i,P in enumerate(Ps):
        if all(E[q] is not None and E[q]<=eps for q in Ps[i:]): return P
    return None
rows=[]; out={}
for name,d in G.items():
    R=d['res']; E={}
    E['ms_g']={P:R[f'graded_{P}'].get('ms_oracle') for P in Ps}
    E['ms_u']={P:R[f'uni_{P}'].get('ms_oracle') for P in Ps}
    E['ms']={P:best(E['ms_u'][P],E['ms_g'][P]) for P in Ps}
    E['B2']={P:best(R[f'uni_{P}']['B2'],R[f'graded_{P}']['B2']) for P in Ps}
    E['B3']={P:best(R[f'uni_{P}']['B3'],R[f'graded_{P}']['B3']) for P in Ps}
    E['fper']={P:g(d['fper'],P) for P in Ps}
    E['base']={P:best(E['B2'][P],E['B3'][P],E['fper'][P]) for P in Ps}
    ratio={P:(E['base'][P]/E['ms'][P] if E['ms'][P] and E['base'][P] else None) for P in Ps}
    rf={P:(E['fper'][P]/E['ms'][P] if E['ms'][P] and E['fper'][P] else None) for P in Ps}
    pe={eps:{m:peps(E[m],eps) for m in ('ms','B2','B3','fper','base')} for eps in (1e-3,1e-5)}
    out[name]=dict(E=E,ratio=ratio,ratio_fper=rf,peps=pe)
    print(name,'E(base)/E(ms):',' '.join(f'{P}:{ratio[P]:.2g}' if ratio[P] else f'{P}:-' for P in Ps),
          '| P_eps 1e-3 ms/base',pe[1e-3]['ms'],pe[1e-3]['base'],'| 1e-5 ms/base',pe[1e-5]['ms'],pe[1e-5]['base'],
          '| best base@385:', min(('fper',E['fper'][385]),('B3',E['B3'][385]),('B2',E['B2'][385]),key=lambda t:t[1] if t[1] else 9)[0])
json.dump(out,open('G-analysis.json','w'),indent=1,default=str)
