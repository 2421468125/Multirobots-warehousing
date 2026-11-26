"""Select a saved tiny-v1 checkpoint on validation episodes; test once on other seeds."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys

from paper_evaluate import __file__ as EVALUATOR


def score(path, count, first_seed, out):
    subprocess.run([sys.executable, EVALUATOR, '--checkpoint', str(path), '--out', str(out),
                    '--episodes', str(count), '--seed', str(first_seed)], check=True)
    with out.open(encoding='utf-8') as f:
        return statistics.mean(int(row['team_return']) for row in csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--budget', type=int, default=40_000_000)
    parser.add_argument('--interval', type=int, default=1_000_000)
    args = parser.parse_args()
    if args.interval < 1 or args.budget < args.interval or args.budget % args.interval:
        parser.error('budget must be a positive multiple of interval')
    candidates = [(s, args.run / f'step_{s}.pt') for s in range(args.interval, args.budget + 1, args.interval)]
    if not all(p.is_file() for _, p in candidates):
        parser.error('one or more required snapshots do not exist; finish training first')
    out = args.run / ('evaluation-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    out.mkdir()
    # Locally specified rule: use 16 shared evaluation seeds; ties go to the earlier checkpoint.
    scores = [(score(p, 16, 50000, out / f'validation-{s}.csv'), s, p) for s, p in candidates]
    val, step, policy = max(scores, key=lambda item: (item[0], -item[1]))
    test = score(policy, 100, 60000, out / 'test-100.csv')
    result = {'policy': str(policy), 'selected_step': step, 'validation_team_return': val,
              'test_team_return': test, 'metric': 'deliveries per 500 joint steps',
              'validation_seed_start': 50000, 'test_seed_start': 60000}
    (out / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result, flush=True)


if __name__ == '__main__':
    main()
