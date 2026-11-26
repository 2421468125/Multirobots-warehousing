"""Evaluate frozen cross-map policies on identical layout/spawn schedules. Raw rewards only."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import statistics

import gymnasium as gym
import numpy as np
import torch
import rware
from transfer_env import make_env, make_layout
from warehouse_eval import load_actors


def paper_rows():
    """Native tiny storage sites and goals, for a source-geometry control under v2 physics."""
    env = gym.make('rware-tiny-4ag-v2', disable_env_checker=True)
    try:
        w = env.unwrapped
        h, width = w.grid_size
        goals = set(w.goals)
        return tuple(''.join('g' if (x,y) in goals else '.' if w._is_highway(x,y) else 'x'
                             for x in range(width)) for y in range(h))
    finally:
        env.close()


def cases(suite):
    # Validation is never used as final test. Challenge N=6 is deliberately outside training 2–4.
    if suite == 'pilot':
        return [('source',0,4),('train',0,4),('validation',0,4),('validation',1,4)]
    if suite == 'validation':
        return [('source',0,4),('train',0,4)] + [('validation',i,4) for i in range(8)]
    return [('source',0,4),('train',0,4)] + [('test',i,4) for i in range(12)] + [
        ('stress',i,n) for n in (4,6) for i in range(4)]


def policy(path):
    if path == 'random':
        return None, None
    ck = torch.load(path, weights_only=True, map_location='cpu')
    if 'agents' in ck:
        return ck, None
    from transfer_models import make_checkpoint_model
    return ck, make_checkpoint_model(ck).eval()


@torch.inference_mode()
def score(env, seed, ck, model, actors):
    if model is not None:
        if ck.get('policy_version') == 'acppo-traffic-v2':
            from transfer_traffic import coord_features
            def features(env):
                return coord_features(env, potentials=False, diagnostics=False)
        else:
            from transfer_features import features
    obs, _ = env.reset(seed=seed)
    torch.manual_seed(seed + 16127)
    rng = np.random.default_rng(seed + 16127)
    total = steps = 0
    first = None
    while True:
        if ck is None:
            actions = rng.integers(0,5,len(env.agents)).tolist()
        elif actors is not None:
            logits = torch.stack([a(torch.as_tensor(o, dtype=torch.float32)) for a,o in zip(actors,obs)])
            actions = torch.multinomial(logits.softmax(-1), 1).squeeze(-1).tolist()
        else:
            feat, _ = features(env)
            actions = model.act(torch.as_tensor(feat, dtype=torch.float32).unsqueeze(0))[0][0].tolist()
        obs, rewards, end, truncated, _ = env.step(actions)
        steps += 1; delivered = int(sum(rewards)); total += delivered
        if delivered and first is None:
            first = steps
        if end or truncated:
            return steps, total, first


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', action='append', required=True, metavar='LABEL=CHECKPOINT',
                   help='repeat; use LABEL=random for uniform actions')
    p.add_argument('--suite', choices=['pilot','validation','final'], default='validation')
    p.add_argument('--episodes', type=int, default=4, help='paired episodes per layout/count')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.episodes < 1: p.error('episodes must be positive')
    torch.set_num_threads(1)
    paths = dict(v.split('=',1) for v in args.policy)
    if len(paths) != len(args.policy): p.error('duplicate policy label')
    models = {k:policy(v) for k,v in paths.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    summaries, skipped, maps = defaultdict(list), [], {}
    with (args.out / 'episodes.csv').open('x', newline='', encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['label','training_steps','split','map','layout_sha256','robots','episode_seed','steps','deliveries','per_100','first_delivery_step'])
        for split,idx,n in cases(args.suite):
            rows = paper_rows() if split=='source' else tuple(make_layout(split,idx))
            code=hashlib.sha256('\n'.join(rows).encode()).hexdigest()
            maps[f'{split}:{idx}']={'rows':rows,'sha256':code}
            env = make_env(rows,n,max_steps=500)
            try:
                for label,(ck,model) in models.items():
                    if ck is not None and 'agents' in ck and len(ck['agents'])!=n:
                        skipped.append(f'{label} {split}:{idx} N={n}: fixed agent count'); continue
                    actors=load_actors(ck,env,'cpu') if ck is not None and 'agents' in ck else None
                    # Disjoint spawn/action seeds across *suites*, independent of held-out map generation.
                    for ep in range(args.episodes):
                        seed={'pilot':710000,'validation':1710000,'final':2710000}[args.suite]+10000*list(('source','train','validation','test','stress')).index(split)+idx*317+ep
                        steps,d,first=score(env,seed,ck,model,actors)
                        writer.writerow([label,None if ck is None else ck['steps'],split,idx,code,n,seed,steps,d,100*d/steps,first]); f.flush()
                        summaries[label,split,n].append(d)
            finally: env.close()
    with (args.out/'summary.csv').open('x', newline='', encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['policy','split','robots','episodes','mean_deliveries_per_500','mean_deliveries_per_100','fraction_episodes_with_delivery'])
        for (label,split,n),ds in summaries.items():
            mean=statistics.mean(ds); w.writerow([label,split,n,len(ds),mean,mean/5,sum(d>0 for d in ds)/len(ds)])
            print(f'{label:16s} {split:12s} robots={n} episodes={len(ds):3} deliveries/500={mean:.3f}',flush=True)
    (args.out/'manifest.json').write_text(json.dumps({'suite':args.suite,'episodes_per_layout':args.episodes,'policies':paths,'layouts':maps,'skipped':skipped},indent=2),encoding='utf-8')


if __name__=='__main__': main()
