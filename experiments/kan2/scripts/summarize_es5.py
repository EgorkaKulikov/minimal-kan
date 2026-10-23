"""ES5 summary per plan ES5-p2 s.3, p3 s.5-6 -> raw/ES5-summary.txt"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json,glob,math,os
import numpy as np
R=str(_P.RAW)+'/'
KN={6:6,7:7,8:8,9:9,10:9};O=[];A=[]
def P(*a):O.append(' '.join(map(str,a)))
def f(x):return'-'if x is None else'%.3g'%x
def med(x):
 x=sorted(x);n=len(x)
 return None if n==0 else x[n//2] if n%2 else (x[n//2-1]+x[n//2])/2
P('## 1 integrity: part n_rec n_seeds status nonfinite dup step_calls adam_steps budget')
for p in sorted(glob.glob(R+'ES5-P*.json')):
 if p.endswith('stamp.json'):continue
 rs=json.load(open(p))['records'];A+=rs;st={};nf=0;ks=[];T=[r for r in rs if r['variant']!='A1']
 for r in rs:
  st[r['status']]=st.get(r['status'],0)+1;ks.append((r['variant'],r['seed']))
  nf+=sum(1 for q in('E','E_inf','E_dx','E_dy') if r[q] is not None and not math.isfinite(r[q]))
 P(os.path.basename(p)[4:-5],len(rs),len({r['seed'] for r in rs}-{None}),st,nf,len(ks)-len(set(ks)),sorted({r['n_step_calls'] for r in T}),sorted({r['adam_steps'] for r in T}),sorted({str(r['budget']) for r in rs}))
D=json.load(open(R+'ES5-deterministic.json'))['records']
for r in D:r['variant']={'A3-spec':'spec-i0','A3-B':'B-i0','A1':'A1d'}[r['arch']];r['budget']='x1'
P('deterministic n_rec=%d status=%s'%(len(D),sorted({r['status'] for r in D})));A+=D
def G(c,v,b='x1',q='E'):return{r['seed']:r[q] for r in A if r['task']==c[0] and float(r['param'])==c[1] and r['variant']==v and (r['budget']or'x1')==b}
def V(c,v,q='E'):return next(iter(G(c,v,q=q).values()),None)
def C(t,r):
 x=[];wt=wr=rf=0
 for s in sorted(set(t)&set(r)):
  a,b=t[s],r[s]
  if a>=.5 or b>=.5:rf+=1;continue
  if a<1e-13 and b<1e-13:continue
  x.append(math.inf if a<1e-13 else 0. if b<1e-13 else b/a);wt+=a<b;wr+=b<a
 n=len(x);m=med(x)
 o='UNDET' if n<6 else 'WIN' if m>=2 and wt>=KN[n] else 'LOSS' if m<=.5 and wr>=KN[n] else 'PARITY'
 return o,n,m,wt,wr,rf
P('## 2 H-ES5.1 spec(i) no training: cfg E E_inf | spec(i)+train: E_init E (observation)')
mx=0
for r in D:
 if r['variant']=='spec-i0':
  c=(r['task'],float(r['param']));mx=max(mx,r['E_inf'])
  P(c,f(r['E']),f(r['E_inf']),'|',f(V(c,'spec-i','E_init')),f(V(c,'spec-i')))
P('max E_inf=%s; H-ES5.1 (E_inf<=1e-12, 12 cfg):'%f(mx),'CONFIRMED' if mx<=1e-12 else 'REFUTED')
H2=[('P1',1.),('P1',2.),('P1',3.),('P2',1.),('P2',2.),('P2',4.),('P4',8.)]
P('## 3 H-ES5.2 spec vs B: cfg medS medB outcome n med(EB/Es) wS wB k(n) refusal_pairs REF | EBi med(EB/EBi) medS/EBi')
det=0;ref=bad=False
for c in H2:
 s=G(c,'spec');b=G(c,'B');o,n,m,wt,wr,rf=C(s,b);mS=med(s.values());mB=med(b.values())
 Ebi=min(V(c,'B-i0'),V(c,'B-i'));RS=mS>=.5;RB=mB>=.5
 P(c,f(mS),f(mB),o,n,f(m),wt,wr,KN.get(n,'-'),rf,'REF(spec)'*RS+'REF(B)'*RB,'|',f(Ebi),f(med([x/Ebi for x in b.values()])),f(mS/Ebi))
 ref|=RS
 if o!='UNDET' and not RB:det+=1;bad|=o!='WIN'
P('H-ES5.2 determined=%d verdict:'%det,'REFUTED' if bad or ref else 'CONFIRMED' if det>=3 else 'UNDETERMINED')
CE={('P1',1.):.120,('P2',1.):.18943,('P3',.1):.390,('P3',.05):.414,('P3',.02):.428}
P('## 4 H-ES5.3 A1 vs spec: cfg E_A1 ceiling medS outcome n med(Es/EA1) wA1 wS refusal_pairs')
bad=los=0
for c,ce in CE.items():
 s=G(c,'spec');a=V(c,'A1d');o,n,m,wt,wr,rf=C({k:a for k in s},s);mS=med(s.values())
 P(c,f(a),ce,f(mS),o,n,f(m),wt,wr,rf,'REF(spec)'*(mS>=.5));los+=o=='LOSS';bad+=o in('WIN','PARITY') or mS>=.5
P('H-ES5.3 verdict:','REFUTED' if bad else 'CONFIRMED' if los==5 else 'UNDETERMINED')
for c,ce in[(('P1',2.),.72),(('P1',3.),.842),(('P2',2.),1.),(('P2',4.),1.),(('P4',2.),.917),(('P4',8.),.917),(('P4',32.),.917)]:P(c,'predetermined by ceiling',ce,'E_A1=%s'%f(V(c,'A1d')))
VS=['spec','B','cub','mlp','spec-i','B-i','B-i0','A1d']
P('## 5 P3 medians E (no verdict):',' '.join(VS))
for e in(.1,.05,.02):c=('P3',e);P(c,*[f(med(G(c,v).values())) for v in VS])
TR=H2+[('P3',.1),('P3',.05),('P3',.02)]
P('## 6 E q25/q50/q75; oor_v = n cells oor_frac>0.01; cub_oor = med/max oor_frac')
for c in TR:
 L=[c]+[v+'='+'/'.join(f(x) for x in np.percentile(list(G(c,v).values()),[25,50,75])) for v in('spec','B','cub','mlp')]
 L+=['oor_'+v+'=%d'%sum(x>.01 for x in G(c,v,q='oor_frac').values()) for v in('spec','B','cub')]
 o=list(G(c,'cub',q='oor_frac').values());P(*L,'cub_oor=%s/%s'%(f(med(o)),f(max(o))))
P('## 6b derivative medians E_dx/E_dy (E_dy = u_y or u_t)')
for c in TR:P(c,*[v+'='+f(med(G(c,v,q='E_dx').values()))+'/'+f(med(G(c,v,q='E_dy').values())) for v in('spec','B','cub','mlp')])
P('## 7 budget x1 vs x2: cfg variant med1 med2 med1/med2 ref_cells1 ref_cells2 | outcomes [spec vs B, cub, mlp; A1 vs spec]')
for c in[('P1',1.),('P2',1.)]:
 ok=True
 for v in('spec','B','cub','mlp'):
  e1=G(c,v).values();e2=G(c,v,'x2').values();m1=med(e1);m2=med(e2);r1=sum(x>=.5 for x in e1);r2=sum(x>=.5 for x in e2)
  ok&=.5<m1/m2<2 and r1==r2;P(c,v,f(m1),f(m2),f(m1/m2),r1,r2)
 oo=[]
 for b in('x1','x2'):
  s=G(c,'spec',b);oc=[C(s,G(c,v,b))[0] for v in('B','cub','mlp')]+[C({k:V(c,'A1d') for k in s},s)[0]];oo.append(oc)
  P(c,b,oc,'med(EB/Es)=%s'%f(C(s,G(c,'B',b))[2]))
 ok&=oo[0]==oo[1];P(c,'budget-independent:',ok)
open(R+'ES5-summary.txt','w').write('\n'.join(O)+'\n');print('\n'.join(O[-15:]))
