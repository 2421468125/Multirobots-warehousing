"""Budgeted ACPPO-VIC factorial experiment. One GPU trainer and at most one CPU evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import gymnasium
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GROUPS = tuple(f'{n:03b}' for n in range(8))
TRAIN_FILES = ('train_transfer.py','transfer_models.py','traffic_model.py','transfer_env.py',
               'transfer_features.py','transfer_traffic.py','traffic_diagnostics.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8'); tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


@contextmanager
def lock_run(out):
    # Process lifetime advisory lock. A killed driver releases it without deleting its outputs.
    f = (out/'.driver.lock').open('a+b'); f.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        f.close(); raise RuntimeError(f'Another driver is using {out}') from None
    try: yield
    finally: f.close()


def schedule(steps, full):
    # name, checkpoint step, suite, map count, episodes/map, N:Q conditions
    result=[]
    for s in ([50000,300000,600000] if full else [50000]):
        if s<steps: result.append(('warm-validation' if s==50000 else f'validation-{s}',s,'validation',8 if full else 4,4 if full else 1,['4:4']))
    result += [('final-validation',steps,'validation',8 if full else 4,4 if full else 1,['4:4']),
               ('primary-test',steps,'test',12,4 if full else 2,['4:4']),
               ('low-NQ',steps,'test',12 if full else 3,4 if full else 1,['2:2','2:4','4:2']),
               ('stress',steps,'stress',4 if full else 2,4 if full else 1,['4:4','6:4']),
               ('corridor',steps,'corridor',2,16 if full else 4,[])]
    return result


def clean_attempt(base):
    if not base.exists() or not any(base.iterdir()): return base
    for n in range(2,10000):
        path=base/f'attempt-{n:03d}'
        if not path.exists(): return path
    raise RuntimeError(f'too many attempts in {base}')


def prior(base, receipt):
    for path in [base,*sorted(base.glob('attempt-*'),reverse=True)]:
        f=path/'completed.json'
        if f.exists() and read_json(f)==receipt: yield path


def check_train(path,seed,bits,steps):
    ck=torch.load(path/'final.pt',map_location='cpu',weights_only=True)
    want=dict(algo='acppo',policy_version='acppo-traffic-v2',obs_dim=94,seed=seed,modules=bits,steps=steps,
              maps='multi',shaping=1.,train_counts=[2,3,4],num_envs=8,rollout=20,clearance_rows=4,
              warm_start_steps=50000,warm_start_candidates=4)
    if any(ck.get(k)!=v for k,v in want.items()): raise ValueError(f'Unexpected checkpoint metadata: {path}')
    if steps>50000 and not (path/'step_50000.pt').is_file(): raise ValueError(f'Missing warm snapshot: {path}')
    last=json.loads((path/'metrics.jsonl').read_text(encoding='utf8').splitlines()[-1]); assert last['event']=='complete' and last['steps']==steps


def execute(out,tag,script,opts):
    logdir=out/'logs'; logdir.mkdir(exist_ok=True)
    log=logdir/(tag+'-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.log')
    cmd=[sys.executable,'-u',str(HERE/script),*map(str,opts)]; print(f'{datetime.now().isoformat(timespec="seconds")} {tag}: {log.name}',flush=True)
    env={**os.environ,'PYTHONHASHSEED':'0','PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
    with log.open('x',encoding='utf8') as f:
        print(json.dumps(cmd),file=f,flush=True)
        code=subprocess.call(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=env)
    if code: raise RuntimeError(f'{tag} exited with code {code}: {log}')


def run_train(out,seed,bits,steps,device,signature):
    base=out/f'seed-{seed}'/bits
    receipt=dict(signature=signature,seed=seed,modules=bits,steps=steps,device=device)
    for completed in prior(base,receipt):
        check_train(completed,seed,bits,steps); return completed
    path=clean_attempt(base)
    execute(out,f'train-{seed}-{bits}','train_transfer.py',['--algo','acppo','--acppo-modules',bits,'--maps','multi','--shaping',1,'--train-counts','2,3,4','--steps',steps,'--seed',seed,'--num-envs',8,'--rollout',20,'--save-every',50000,'--log-every',10000,'--device',device,'--out',path])
    check_train(path,seed,bits,steps); write_json(path/'completed.json',receipt)
    return path


def run_eval(out,seed,bits,path,steps,stages,signature):
    dirs=[]
    for stage,s,suite,nmap,nrep,conditions in stages:
        checkpoint=path/('final.pt' if s==steps else f'step_{s}.pt')
        base=path/'eval'/stage
        receipt=dict(signature=signature,weights=digest(checkpoint),suite=suite,maps=nmap,episodes=nrep,conditions=conditions)
        dest=None
        for match in prior(base,receipt):
            if (match/'manifest.json').is_file() and (match/'episodes.csv').is_file(): dest=match; break
        if dest is None:
            dest=clean_attempt(base)
            options=['--checkpoint',checkpoint,'--suite',suite,'--episodes',nrep,'--out',dest]
            if suite!='corridor': options+=['--maps',nmap,'--conditions',*conditions]
            execute(out,f'eval-{seed}-{bits}-{stage}','eval_traffic.py',options)
        with (dest/'episodes.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        expected=nmap*nrep*max(1,len(conditions))
        if len(rows)!=expected or not all(str(r['modules'])==bits and int(r['training_seed'])==seed and int(r['training_steps'])==s for r in rows):
            raise ValueError(f'{dest}: incorrect samples/weights; expected {expected}, got {len(rows)}')
        if not (dest/'manifest.json').is_file(): raise ValueError(f'Missing evaluation manifest: {dest}')
        write_json(dest/'completed.json',receipt); dirs.append((stage,dest))
    return dirs


def run(args):
    steps=args.steps; seeds=args.seeds; bits_list=sorted(args.groups); out=args.out.resolve()
    if any(b not in GROUPS for b in bits_list) or len(set(bits_list))!=len(bits_list): raise ValueError('expected unique three-bit groups')
    if len(set(seeds))!=len(seeds) or min(seeds)<0: raise ValueError('expected distinct nonnegative training seeds')
    total=len(seeds)*len(bits_list)*steps
    if not 50000<=steps<=5000000 or total>args.max_train_steps: raise ValueError(f'{total:,} training steps exceeds budget or per-run limits; default budget 1M')
    stages=schedule(steps,args.full_eval); eval_budget=sum(nmap*reps*max(1,len(cs))*(80 if suite=='corridor' else 500) for _,_,suite,nmap,reps,cs in stages)*len(seeds)*len(bits_list)
    print(f'{total:,} training joint steps; at most {eval_budget:,} frozen evaluation steps; 1 trainer + 1 CPU evaluator.')
    if args.dry_run: return
    if args.device=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA requested but unavailable')
    train_hash={n:digest(HERE/n) for n in TRAIN_FILES}; eval_hash={**train_hash,'eval_traffic.py':digest(HERE/'eval_traffic.py')}
    version=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,gymnasium=gymnasium.__version__,device=args.device,
                 gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,cuda=torch.version.cuda)
    protocol=dict(steps=steps,seeds=seeds,groups=bits_list,stages=stages,training_budget=total,frozen_env_step_limit=eval_budget,versions=version,
                  train_source_sha256=train_hash,eval_source_sha256=eval_hash,pythonhashseed='0',warm_start='first 50000 joint steps; even creation index; best of 4 legal resets; natural evaluation')
    out.mkdir(parents=True,exist_ok=True)
    with lock_run(out):
        manifest_path=out/'manifest.json'
        manifest={'protocol':protocol,'status':'running','evaluations':[]}
        if manifest_path.is_file() and read_json(manifest_path)['protocol']!=json.loads(json.dumps(protocol)):
            raise ValueError('output contains a different protocol, code or configuration; use a new --out')
        write_json(manifest_path,manifest); evals=[]
        try:
            futures=[]
            with ThreadPoolExecutor(max_workers=1) as pool:
                for seed in seeds:
                    for bits in bits_list:
                        for fut in futures:
                            if fut.done(): fut.result()  # stop new training if scoring fails
                        path=run_train(out,seed,bits,steps,args.device,{'code':train_hash,'versions':version})
                        futures.append(pool.submit(run_eval,out,seed,bits,path,steps,stages,eval_hash))
                for f in futures: evals+=f.result()
            manifest['evaluations']=[{'stage':k,'directory':str(v.relative_to(out))} for k,v in evals]
            write_json(manifest_path,manifest)
            from traffic_results import summarize
            summarize(out,evals); manifest['status']='complete'
        except BaseException as err:
            manifest.update(status='interrupted' if isinstance(err,KeyboardInterrupt) else 'failed',error=f'{type(err).__name__}: {err}'); raise
        finally: write_json(manifest_path,manifest)
    print(f'Completed: {out}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'runs/traffic-v2-screen')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--seeds',nargs='+',type=int,default=[7]); parser.add_argument('--groups',nargs='+',default=list(GROUPS))
    parser.add_argument('--steps',type=int,default=100000,help='joint training steps per seed/group')
    parser.add_argument('--max-train-steps',type=int,default=1000000,help='explicit ceiling for this whole matrix')
    parser.add_argument('--full-eval',action='store_true',help='all diagnostic maps and repetitions from the design, not the resource-limited screen')
    parser.add_argument('--dry-run',action='store_true',help='print step budgets without training')
    run(parser.parse_args())
