"""Resume an interrupted pooled confirmation without altering any source or seed.

Only invoke after the original driver and all worker processes have stopped.
Incomplete run directories and logs are archived before retrying.
"""
import argparse,os,shutil,sys,tempfile,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from transfer import PIN,sha,read,write,launch
from pooled import jobs,stage_sources,report


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--runs',type=Path,required=True);p.add_argument('--pilot-dir',type=Path,required=True);p.add_argument('--reason',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();assert a.workers>0
    root=a.runs.resolve();repo=a.repo.resolve();pilot=a.pilot_dir.resolve();stage=root/'_frozen';manifest=read(root/'manifest.json');assert manifest['series']=='confirm' and manifest['pin']==PIN
    if (root/'complete.json').exists():raise RuntimeError('Confirmation already complete')
    identity={f.name:sha(f.read_bytes()) for f in (HERE/'pooled.py',HERE/'PROTOCOL.md',HERE.parent/'transfer.py',HERE.parent/'transfer_targets.py',HERE.parent/'PROTOCOL.md')};identity['pooled_protocol']=sha((HERE/'PROTOCOL.md').read_bytes());identity['transfer_protocol']=sha((HERE.parent/'PROTOCOL.md').read_bytes());assert manifest['identity']==identity
    prior=read(pilot/'manifest.json');assert prior['identity']==identity and prior['source_hashes']==manifest['source_hashes'] and prior['series']=='pilot' and read(pilot/'complete.json')==dict(passed=True,series='pilot',splits=4)
    with tempfile.TemporaryDirectory() as tmp:
        original,hashes=stage_sources(repo,Path(tmp)/'stage');assert original==manifest['original_source_hashes'] and hashes==manifest['source_hashes']
    assert {f.name:sha(f.read_bytes()) for f in stage.glob('*.py')}==hashes
    plan=jobs('confirm');assert [(r,int(s)) for r,s in (l.split() for l in (root/'jobs.txt').read_text().splitlines())]==plan
    archive=root/'interrupted'/time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());archive.mkdir(parents=True,exist_ok=False);write(archive/'reason.json',dict(reason=a.reason,hashes=hashes))
    required=('protocol.json','candidates_before_test.json','screen_before_test.json','selected_before_test.json','regularization_before_test.json','coverage_before_test.json','regularization_results.json','coverage_results.json','results.json');pending=[]
    for family,s in plan:
        d=root/f'run_{s}';log=root/f'run_{s}.log';complete=False
        if all((d/n).is_file() for n in required):
            try:
                rr=read(d/'results.json');complete=rr['seed']==s and rr['regime']==family and len(rr['rows'])==13
                for name in required:read(d/name)
            except (ValueError,KeyError,OSError):complete=False
        if not complete:
            for item in (d,log):
                if item.exists():shutil.move(str(item),archive/item.name)
            pending.append((family,s))
    for name in ('job_status.json','base_audit.json','coverage_audit.json','audit_base.py.log','audit_coverage.py.log','costs.json','primary_summary.json'):
        item=root/name
        if item.exists():shutil.move(str(item),archive/item.name)
    write(archive/'pending.json',pending);env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    def one(job):
        r,s=job;code=launch([sys.executable,str(stage/'run.py'),'--repo',str(repo),'--regime',r,'--seed',str(s),'--out',str(root/f'run_{s}')],root/f'run_{s}.log',env);return dict(family=r,seed=s,returncode=code)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:statuses=list(pool.map(one,pending))
    write(archive/'retry_status.json',statuses)
    if any(r['returncode'] for r in statuses):raise RuntimeError('Retry failed; logs retained')
    for script,name in (('audit_base.py','base_audit.json'),('audit_coverage.py','coverage_audit.json')):
        if launch([sys.executable,str(stage/script),'--repo',str(repo),'--runs',str(root),'--out',str(root/name)],root/(script+'.log'),env):raise RuntimeError('Audit failed: '+script)
    report(root,plan);write(root/'complete.json',dict(passed=True,series='confirm',splits=len(plan)))
if __name__=='__main__':main()
