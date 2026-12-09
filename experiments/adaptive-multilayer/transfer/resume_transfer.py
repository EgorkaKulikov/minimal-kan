"""Resume an interrupted *existing* transfer series without changing any job or source.
Only invoke after the original driver and its worker processes have stopped.
Interrupted directories/logs are archived, never overwritten or excluded.
"""
import argparse, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from transfer import HERE,PIN,prepare,read,write,sha,launch,costs,summarize
from transfer_targets import jobs


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--pilot-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--reason',required=True);a=p.parse_args()
    repo=a.repo.resolve();root=a.runs.resolve();pilot=a.pilot_dir.resolve()
    manifest=read(root/'manifest.json');assert manifest['series']=='confirm' and manifest['pin']==PIN
    identity={p.name:sha(p.read_bytes()) for p in (HERE/'transfer.py',HERE/'transfer_targets.py',HERE/'PROTOCOL.md')};assert manifest['identity']==identity
    plan=jobs('confirm');assert [(r,int(s)) for r,s in (l.split() for l in (root/'jobs.txt').read_text().splitlines())]==plan
    assert read(pilot/'complete.json')==dict(passed=True,series='pilot',splits=4)
    prior=read(pilot/'manifest.json');assert prior['pin']==PIN and prior['identity']==identity and prior['source_hashes']==manifest['source_hashes']
    with tempfile.TemporaryDirectory() as tmp:
        hashes=prepare(repo,Path(tmp)/'stage','confirm')
        assert hashes==manifest['source_hashes']
    stage=root/'_frozen';assert {p.name:sha(p.read_bytes()) for p in stage.glob('*.py')}==hashes
    if (root/'complete.json').exists(): raise RuntimeError('Series already complete')
    archive=root/'interrupted'/time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());archive.mkdir(parents=True,exist_ok=False)
    write(archive/'reason.json',dict(reason=a.reason,source_hashes=hashes))
    required=('protocol.json','candidates_before_test.json','screen_before_test.json','selected_before_test.json','regularization_before_test.json','coverage_before_test.json','regularization_results.json','coverage_results.json','results.json')
    pending=[]
    for family,seed in plan:
        d=root/f'run_{seed}';log=root/f'run_{seed}.log'
        complete=False
        if all((d/name).is_file() for name in required):
            try:
                rr=read(d/'results.json');complete=rr['seed']==seed and rr['regime']==family and len(rr['rows'])==11
                for name in required:read(d/name)
            except (ValueError,KeyError,OSError):complete=False
        if not complete:
            for item in (d,log):
                if item.exists():shutil.move(str(item),archive/item.name)
            pending.append((family,seed))
    for name in ('job_status.json','base_audit.json','coverage_audit.json','audit_base.py.log','audit_coverage.py.log','costs.json','primary_summary.json'):
        item=root/name
        if item.exists():shutil.move(str(item),archive/item.name)
    write(archive/'pending.json',pending)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    def one(job):
        family,seed=job
        code=launch([sys.executable,str(stage/'run.py'),'--repo',str(repo),'--regime',family,'--seed',str(seed),'--out',str(root/f'run_{seed}')],root/f'run_{seed}.log',env)
        return dict(family=family,seed=seed,returncode=code)
    with ThreadPoolExecutor(max_workers=a.workers) as pool: statuses=list(pool.map(one,pending))
    write(archive/'retry_status.json',statuses)
    if any(r['returncode'] for r in statuses):raise RuntimeError('Retry failed, all logs retained')
    for script,name in (('audit_base.py','base_audit.json'),('audit_coverage.py','coverage_audit.json')):
        cmd=[sys.executable,str(stage/script),'--repo',str(repo),'--runs',str(root),'--out',str(root/name)]
        if launch(cmd,root/(script+'.log'),env):raise RuntimeError('Audit failed: '+script)
    base=read(root/'base_audit.json');cov=read(root/'coverage_audit.json')
    assert base['complete'] and cov['complete'] and base['candidate_count']==193*len(plan) and base['screen_count']==250*len(plan) and cov['score_candidates_checked']==176*len(plan) and len(cov['records'])==55*len(plan)
    assert all(r['clip']==0 for r in cov['records'])
    write(root/'costs.json',costs(root,plan));write(root/'primary_summary.json',summarize(cov['records'],plan));write(root/'complete.json',dict(passed=True,series='confirm',splits=len(plan)))

if __name__=='__main__':main()
