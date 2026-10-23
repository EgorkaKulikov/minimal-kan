import json, statistics as st
D=json.load(open('D.json')); out={}
ms=['ms','B2','B3','rbf','cheb','fper','mlp']
for t in ('d1','d2','d3'):
    print('==',t,'  method  e11(med)  e12(med)  F=e12/e11(med)  e22(med)')
    for m in ms:
        v=[D[f'{t}|{m}|{s}'] for s in (1,2,3)]
        e11=st.median(x[0] for x in v); e12=st.median(x[1] for x in v); e22=st.median(x[2] for x in v)
        F=st.median(x[1]/x[0] for x in v)
        out[f'{t}|{m}']=dict(e11=e11,e12=e12,F=F,e22=e22,Fs=[x[1]/x[0] for x in v])
        print(f'   {m:5s} {e11:.2e} {e12:.2e} {F:9.3g} {e22:.2e}  F_seeds={[round(x[1]/x[0],2) for x in v]}')
json.dump(out,open('D-analysis.json','w'),indent=1)
