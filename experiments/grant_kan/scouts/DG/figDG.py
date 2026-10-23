import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
D=json.load(open('D-analysis.json')); G=json.load(open('G.json'))
ms=['ms','B2','B3','rbf','cheb','fper','mlp']; lab=['ms','quad B','cubic B','RBF','Cheb','Fourier per.','MLP']
fig,ax=plt.subplots(1,3,figsize=(13,3.8))
x=np.arange(len(ms)); w=0.27
for i,t in enumerate(('d1','d2','d3')):
    ax[0].bar(x+(i-1)*w,[D[f'{t}|{m}']['F'] for m in ms],w,label={'d1':'sin','d2':'damped sin','d3':'Runge'}[t])
ax[0].set_yscale('log'); ax[0].set_xticks(x); ax[0].set_xticklabels(lab,rotation=35,fontsize=8)
ax[0].set_ylabel('forgetting F = e1(after task 2)/e1(after task 1)'); ax[0].set_title('D: continual learning'); ax[0].legend(fontsize=7)
Ps=[25,49,97,193,385]
for k,name in enumerate(('dosc_W20_m3','dosc_W50_m3')):
    R=G[name]['res']; a=ax[1+k]
    for key,grid,lb,st in (('ms_oracle','graded','ms (oracle ET), graded','o-'),('ms_oracle','uni','ms (oracle ET), uniform','o--'),('B3','graded','cubic B, graded','s-'),('B2','graded','quad B, graded','^-')):
        y=[R[f'{grid}_{P}'].get(key) for P in Ps]; a.loglog([P for P,v in zip(Ps,y) if v],[v for v in y if v],st,label=lb,ms=4)
    fp=G[name]['fper']; a.loglog(Ps,[fp.get(str(P),fp.get(P)) for P in Ps],'k*-',label='Fourier periodic (scout-2)')
    a.set_title(f'G: {name}'); a.set_xlabel('P'); a.set_ylabel('test RMSE'); a.legend(fontsize=7)
plt.tight_layout(); import os; plt.savefig(os.path.join(os.environ.get('SCOUT_FIG_DIR', '.'), 'scoutDG.pdf'))
print('ok')
