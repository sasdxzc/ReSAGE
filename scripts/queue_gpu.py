"""One case per process, deterministic GPU assignment. Re-run only missing jobs."""
from pathlib import Path
import subprocess,sys,os,concurrent.futures,fcntl
os.chdir(Path(__file__).resolve().parents[1])
stage,tag=sys.argv[1:3]
assert stage in ('val','test') and tag.isidentifier()
run=Path('outputs')/tag
run.mkdir(parents=True,exist_ok=True)
lock=open(run/(stage+'.lock'),'a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
jobs=[(d,h) for d in ('ETTm1','Weather','Traffic','ECL','ETTh2') for h in (96,48,24)]
def worker(gpu,queue):
    for d,h in queue:
        if (run/d/f'H{h}'/(stage+'.json')).exists():continue
        label=f'{stage}_{d}_{h}'
        print('GPU',gpu,'start',label,flush=True)
        with open(run/(label+'.log'),'w') as log:
            subprocess.run([sys.executable,'-Bu','run.py',stage,d,str(h),tag],stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),check=True)
        print('GPU',gpu,'done',label,flush=True)
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    futures=[pool.submit(worker,g,jobs[g::2]) for g in (0,1)]
    for fut in futures:fut.result()
print('COMPLETE',stage,flush=True)
