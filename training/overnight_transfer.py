"""Bounded overnight protocol: two full runs, validation, frozen test, then matched short ablations."""
import argparse
import csv
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ALGOS = ('seac', 'acppo')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT/'runs/transfer-night')
    p.add_argument('--steps', type=int, default=2_000_000)
    p.add_argument('--short', type=int, default=50_000)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--seed', type=int, default=7)
    args = p.parse_args(); out = args.out.resolve()
    if args.steps<args.short or args.short<=0 or args.steps%args.short: p.error('steps must be a positive multiple of short')
    out.mkdir(parents=True,exist_ok=False)  # protect earlier runs
    baseline=ROOT/'runs/paper-tiny-s0/step_2000000.pt'
    if not baseline.is_file(): raise FileNotFoundError(baseline)
    events=out/'events.jsonl'
    def event(**item):
        row=json.dumps({'time':datetime.now().isoformat(timespec='seconds'),**item}); print(row,flush=True)
        with events.open('a',encoding='utf8') as f: print(row,file=f)
    def launch(label,script,options):
        cmd=[sys.executable,'-u',str(HERE/script),*map(str,options)]
        with (out/(label+'.log')).open('x',encoding='utf8') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        event(start=label,pid=proc.pid,command=cmd); return proc
    def check(label,proc):
        code=proc.wait(); event(finish=label,exit_code=code)
        if code: raise RuntimeError(f'{label} failed ({code}); see {out/ (label+".log")}')
    def train(label,algo,steps,maps,weight):
        return launch(label,'train_transfer.py',['--algo',algo,'--steps',steps,'--device',args.device,'--out',out/label,'--maps',maps,'--shaping',weight,'--seed',args.seed,'--num-envs',8,'--rollout',20,'--train-counts','2,3,4','--save-every',args.short,'--log-every',10000])
    def evaluate(name,suite,policies,episodes):
        options=['--suite',suite,'--episodes',episodes,'--out',out/name]
        for k,v in policies.items(): options+=['--policy',f'{k}={v}']
        check(name,launch(name,'eval_transfer.py',options))
    def both(jobs):
        # Join both even when one fails; leave complete logs and artifacts in either case.
        failed=[]
        for name,proc in jobs.items():
            try: check(name,proc)
            except RuntimeError as err: failed.append(str(err))
        if failed: raise RuntimeError('; '.join(failed))
    event(protocol='2M improved runs then matched short controls; milestones validation-only. Final weights preselected, no test-based selection.')
    sources=[HERE/name for name in ('transfer_env.py','transfer_models.py','transfer_features.py','train_transfer.py','eval_transfer.py','overnight_transfer.py')]
    (out/'sources.json').write_text(json.dumps({p.name:sha256(p.read_bytes()).hexdigest() for p in sources},indent=2),encoding='utf-8')
    def gpu_sample(phase):
        if args.device != 'cuda': return
        r=subprocess.run(['nvidia-smi','-i','0','--query-gpu=memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
        if r.returncode==0:
            path=out/'whole-gpu.csv'; new=not path.exists()
            with path.open('a',newline='',encoding='utf-8') as f:
                w=csv.writer(f)
                if new: w.writerow(['time','phase','whole_gpu_used_mib','total_mib','utilization_pct'])
                w.writerow([datetime.now().isoformat(timespec='seconds'),phase,*map(str.strip,r.stdout.strip().split(','))])
    gpu_sample('before_two_new_runs')
    children={alg:train(alg,alg,args.steps,'multi',1.0) for alg in ALGOS}
    # Evaluate live from completed snapshots without interfering with the optimizer processes.
    with ThreadPoolExecutor(max_workers=1) as cpu:
        first=None
        while any(proc.poll() is None for proc in children.values()):
            gpu_sample('training')
            if first is None and all((out/alg/f'step_{args.short}.pt').is_file() for alg in ALGOS):
                ps={alg:out/alg/f'step_{args.short}.pt' for alg in ALGOS}
                ps.update({f'{alg}-init':out/alg/'baseline.pt' for alg in ALGOS})
                first=cpu.submit(evaluate,'early-validation','validation',ps,2)
            if any(proc.poll() not in (None,0) for proc in children.values()): break
            time.sleep(15)
        both(children)
        if first is not None: first.result()
    finals={'single-absolute':baseline,**{a:out/a/'final.pt' for a in ALGOS},'random':'random'}
    # Start no more than two new GPU training processes at once. Keep the old 40M run separate.
    with ThreadPoolExecutor(max_workers=1) as cpu:
        scoring=cpu.submit(evaluate,'final-test','final',finals,4)
        for mode,weight,suffix in [('multi',0.,'sparse'),('fixed',1.,'fixed')]:
            jobs={a+'-'+suffix:train(a+'-'+suffix,a,args.short,mode,weight) for a in ALGOS}; both(jobs)
        scoring.result()
    ps={}
    for a in ALGOS:
        ps[a+'-multi-shaped']=out/a/f'step_{args.short}.pt'
        for suff in ('sparse','fixed'): ps[a+'-'+suff]=out/(a+'-'+suff)/'final.pt'
    evaluate('ablation-validation','validation',ps,4)
    event(status='complete',note='One training seed. Compare map-level dispersion and raw episode CSV; do not claim universal transfer.')


if __name__=='__main__': main()
