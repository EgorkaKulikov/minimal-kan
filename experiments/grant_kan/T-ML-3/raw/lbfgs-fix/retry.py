import sys, os, json
sys.path.insert(0, os.path.abspath('experiments/grant_kan/T-ML-3'))
os.chdir('experiments/grant_kan/T-ML-3')
import torch; torch.set_num_threads(1)
import tml3_p6 as P
jid=sys.argv[1]
rows=[json.loads(l) for l in open('raw/p6-pilot-L1-scaled.jsonl')]
row=[r for r in rows if r['job']['id']==jid][0]; job=row['job']
r=P.one_start(job['target'], job['variant'], job['w'], job['seed'], job['epochs'], job['lbfgs_iter'], job['args'])
old=row['result']
out={'id':jid,'old':{k:old[k] for k in ('rmse_train','rmse_test','learned','lbfgs_evals')},
     'new':{k:r[k] for k in ('rmse_train','rmse_test','learned','lbfgs_evals','lbfgs_iters','best_at','rmse_train_adam_best','seconds')}}
print(json.dumps(out))
