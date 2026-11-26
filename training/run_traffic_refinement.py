"""Fixed follow-up: start both 000 and 111 at the same 2M weights, test on unused layouts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

import torch
from run_traffic_ablation import ROOT,HERE,execute,write_json
from transfer_env import make_layout


def run(out, parent, map_config):
    out=out.resolve(); parent=parent.resolve(); case=json.loads(map_config.read_text(encoding='utf-8-sig'))
    original=torch.load(parent,map_location='cpu',weights_only=True)
    if (original.get('steps'),original.get('obs_dim'),original.get('algo'))!=(2_000_000,60,'acppo'): raise ValueError('expected the frozen 2M legacy ACPPO policy')
    new=[make_layout('confirmation',i) for i in range(8)]
    known={make_layout(s,i) for s,k in [('train',32),('validation',8),('test',12),('stress',4)] for i in range(k)}
    if len(set(new))!=8 or set(new)&known: raise ValueError('confirmation layouts overlap')
    out.mkdir(parents=True,exist_ok=False)
    plan={'parent_sha256':hashlib.sha256(parent.read_bytes()).hexdigest(),'parent_steps':original['steps'],'new_seed':17,'extra_steps_per_arm':80000,
          'arms':['000','111'],'training_budget':160000,'primary':'8 independent confirmation maps, N4/Q4, 2 paired episodes each, natural reset, same frozen endpoint',
          'corridor':'2 widths, 8 paired episodes/width, 80-step limit','case':'current 5-robot map, seeds 10000..10007',
          'confirmation_layout_sha256':[hashlib.sha256('\n'.join(r).encode()).hexdigest() for r in new],
          'map_config_snapshot':case,'training_sources':{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ('train_transfer.py','transfer_models.py','traffic_model.py','traffic_initialization.py','transfer_traffic.py','transfer_env.py','eval_traffic.py','traffic_diagnostics.py')},'status':'running'}
    write_json(out/'manifest.json',plan)
    try:
        policies={'parent':parent}
        for bits in plan['arms']:
            dest=out/bits
            execute(out,'fit-'+bits,'train_transfer.py',['--algo','acppo','--acppo-modules',bits,'--init-from-acppo',parent,'--maps','multi','--shaping',1,'--train-counts','2,3,4','--steps',80000,'--seed',17,'--num-envs',8,'--rollout',20,'--save-every',40000,'--log-every',10000,'--device','cuda','--out',dest]); policies[bits]=dest/'final.pt'
        results=[]
        for label,p in policies.items():
            if label!='parent':
                ck=torch.load(p,map_location='cpu',weights_only=True)
                assert ck['steps']==80000 and ck['parent_training_steps']==2_000_000 and ck['parent_checkpoint_sha256']==plan['parent_sha256']
            for suite,rep in [('confirmation',2),('corridor',8)]:
                dest=out/f'{label}-{suite}'
                execute(out,f'score-{label}-{suite}','eval_traffic.py',['--checkpoint',p,'--suite',suite,'--episodes',rep,'--out',dest])
                with (dest/'episodes.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
                for condition in ([None] if suite=='confirmation' else ['1','2']):
                    group=[r for r in rows if condition is None or r['corridor_width']==condition]
                    sums=lambda k:sum(int(r[k]) for r in group)
                    results.append(dict(policy=label,condition=suite if condition is None else f'corridor-width-{condition}',episodes=len(group),
                        deliveries_per_500=mean(int(r['deliveries']) for r in group) if condition is None else '',
                        eligible=sums('eligible'),blocked=sums('blocked'),blocked_per_eligible=sums('blocked')/sums('eligible') if sums('eligible') else '',
                        repeat_per_100_robot_steps=100*sums('repeat')/sums('robot_steps'),corridor_complete=sums('corridor_complete') if condition else ''))
            cfg={**case,'checkpoint':str(p),'algo':'acppo'}; cfgpath=out/f'{label}-case.json'; write_json(cfgpath,cfg)
            dest=out/f'{label}-case.csv'; execute(out,'case-'+label,'score_map_config.py',['--config',cfgpath,'--seed',10000,'--episodes',8,'--out',dest]);
            with dest.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
            eligible=sum(int(r['eligible_forwards']) for r in rows); blocked=sum(int(r['blocked_forwards']) for r in rows)
            results.append(dict(policy=label,condition='handdrawn-5',episodes=len(rows),deliveries_per_500=mean(int(r['deliveries']) for r in rows),eligible=eligible,blocked=blocked,blocked_per_eligible=blocked/eligible if eligible else '',repeat_per_100_robot_steps='',corridor_complete=''))
        with (out/'comparison.csv').open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
        plan['status']='complete'
    except BaseException as exc:
        plan.update(status='failed',error=str(exc));raise
    finally: write_json(out/'manifest.json',plan)
    print(out/'comparison.csv',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=ROOT/'runs/traffic-v2-refine'); p.add_argument('--parent',type=Path,default=ROOT/'runs/transfer-final/acppo/final.pt');p.add_argument('--case',type=Path,default=ROOT/'configs/transfer-detour.json');args=p.parse_args();run(args.out,args.parent,args.case)
