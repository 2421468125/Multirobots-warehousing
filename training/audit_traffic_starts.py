"""Audit actual paired warm starts and terminal/rollout reward accounting without training."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

FIELDS = ('creation_index','layout_index','team_size','request_queue_size','start_env_steps',
          'screened','base_seed','selected_seed','candidate_index','estimated_steps')


def audit(paths):
    reference={}; output=[]
    for run in paths:
        config=json.loads((run/'completed.json').read_text(encoding='utf8'))
        seed,bits,steps=config['seed'],config['modules'],config['steps']
        records=sorted((json.loads(line) for line in (run/'training_episodes.jsonl').read_text(encoding='utf8').splitlines()),key=lambda r:r['creation_index'])
        if sum(r['episode_steps'] for r in records)!=steps: raise ValueError(f'{run}: incomplete train-step coverage')
        errors=[]; schedule=[]; screened=0
        for i,r in enumerate(records):
            if i!=r['creation_index'] or bits!=r['modules'] or r['screened']!=(r['start_env_steps']<50000 and i%2==0):
                raise ValueError(f'{run}: invalid warm-start rule at {i}')
            if not r['screened'] and r['selected_seed']!=r['base_seed']: raise ValueError('natural start was changed')
            screened+=int(r['screened']); schedule.append([r[k] for k in FIELDS])
            expected=0.99**r['episode_steps']*sum(r['end_components'].values())-sum(r['initial_components'].values())
            errors.append(abs(r['discounted_shaped_return']-r['discounted_raw_return']-expected))
        tag=hashlib.sha256(json.dumps(schedule,separators=(',',':')).encode()).hexdigest()
        if reference.setdefault(seed,tag)!=tag: raise ValueError(f'{run}: different map/N/Q/reset/creation schedule')
        if max(errors)>1e-6: raise ValueError(f'{run}: potential telescope error {max(errors)}')
        first=[r['first_delivery_step'] for r in records if not r['first_delivery_censored']]
        output.append(dict(modules=bits,training_seed=seed,steps=steps,episodes=len(records),screened=screened,
                           schedule_sha256=tag,max_pbrs_telescope_error=max(errors),raw_train_deliveries=sum(r['raw_deliveries'] for r in records),
                           no_observed_delivery=len(records)-len(first),mean_observed_first_delivery_step=mean(first) if first else None))
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('out',type=Path); args=p.parse_args(); root=args.out.resolve()
    m=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    paths=sorted({(root/e['directory']).parents[1] for e in m['evaluations'] if e['stage']=='primary-test'})
    # A retried evaluation may itself live under eval/<stage>/attempt-NNN.
    paths=sorted({next(p for p in (d,*d.parents) if (p/'training_episodes.jsonl').is_file()) for d in paths})
    if len(paths)!=len(m['protocol']['groups'])*len(m['protocol']['seeds']): p.error('wait until the scheduled paired evaluations are complete')
    rows=audit(paths); dst=root/'start-and-reward-audit.json'; dst.write_text(json.dumps(rows,indent=2),encoding='utf8'); print(f'{len(rows)} paired runs, max potential error {max(r["max_pbrs_telescope_error"] for r in rows):.2g}: {dst}')
