"""Export windowed TEAM return vs training steps from synchronized 500-step RWARE episodes.
No smoothing across training seeds. This is training data, not the independent test score.
"""
import argparse
import csv
import json
import statistics
from pathlib import Path


def curve(run, width):
    totals = {0: (0, 0)}
    env_id = seed = None
    for line in (run / 'metrics.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['event'] == 'start':
            env_id, seed = row['env_id'], row['seed']
            if env_id != 'rware-tiny-4ag-v1' or row['num_envs'] != 4:
                raise ValueError(f'{run}: expected standard 4-environment tiny v1 training')
        if row['event'] in ('progress', 'complete', 'interrupted') and row['steps'] % width == 0:
            if row['steps'] != row['episodes'] * 500:
                raise ValueError('unfinished episode at aggregation boundary')
            totals[row['steps']] = row['deliveries'], row['episodes']
    result = {}
    for s, (d, e) in totals.items():
        if s - width in totals:
            prev_d, prev_e = totals[s - width]
            result[s] = (d - prev_d) / (e - prev_e)
    return seed, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path, nargs='+'); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--window', type=int, default=20000)
    args = p.parse_args()
    if args.window <= 0 or args.window % 2000:
        p.error('window must be a positive multiple of 2000 joint steps')
    curves = [curve(run, args.window) for run in args.run]
    seeds = [s for s, _ in curves]
    if None in seeds or len(set(seeds)) != len(seeds):
        p.error('expected distinct training seeds')
    with args.out.open('x', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['window_end_env_steps', 'episodes_per_seed', 'mean_team_return', 'sample_sd_across_seeds', *[f'seed_{s}' for s in seeds]])
        for s in sorted(set.intersection(*(set(c) for _, c in curves))):
            values = [c[s] for _, c in curves]
            w.writerow([s, args.window//500, statistics.mean(values), statistics.stdev(values) if len(values)>1 else '', *values])


if __name__ == '__main__':
    main()
