"""Freeze the two completed five-robot demo endpoints, score them, then publish a local handoff folder."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from eval_traffic import run as evaluate

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'runs/traffic-v2-refine'
SCORER = ROOT / 'training/score_map_config.py'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case_metrics(path):
    rows = read_rows(path)
    assert [int(r['seed']) for r in rows] == list(range(10000, 10008))
    assert all(int(r['step']) == 500 for r in rows)
    return (sum(int(r['deliveries']) for r in rows) / len(rows),
            100 * sum(int(r['blocked_forwards']) for r in rows) / sum(int(r['eligible_forwards']) for r in rows),
            int(rows[0]['deliveries']))


def export(run, out):
    if out.exists():
        raise FileExistsError(f'Choose a new output folder: {out}')
    base = json.loads((ROOT/'configs/traffic-refined.json').read_text(encoding='utf-8'))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run) as tmp:
        tmp = Path(tmp); package = tmp/'package'; package.mkdir()
        table = ['| 策略 | 8 回合平均交付 / 500 步 | 可行前进受阻率 | 默认种子交付 | 单宽 / 双宽双方通过（各 8 次） |',
                 '|---|---:|---:|---:|---:|']
        provenance = {}
        for bits in ('000', '111'):
            final = run/bits/'final.pt'; parent = OLD/bits/'final.pt'
            ck = torch.load(final, weights_only=True, map_location='cpu')
            if (ck['modules'], ck['parent_checkpoint_sha256'], ck['steps'], ck['parent_training_steps'],
                ck['train_layout'], ck['train_counts']) != (bits, digest(parent), 1_000_000, 2_080_000, base['layout'], [5]):
                raise ValueError(f'Unexpected endpoint or lineage: {final}')
            target = package/f'{bits}.pt'; shutil.copyfile(final, target)
            cfg = package/f'{bits}.json'; cfg.write_text(json.dumps({**base, 'checkpoint': target.name}, indent=2)+'\n', encoding='utf-8')
            case = package/f'{bits}-case.csv'
            subprocess.run([sys.executable, SCORER, '--config', cfg, '--episodes','8','--seed','10000','--out',case], check=True)
            corridor = tmp/f'corridor-{bits}'
            evaluate(target, 'corridor', corridor, episodes=8)
            corridor_csv = package/f'{bits}-corridor.csv'; shutil.copyfile(corridor/'episodes.csv', corridor_csv)
            for label, case_file, passage_file in [('原 8 万步微调', OLD/f'{bits}-case.csv', OLD/f'{bits}-corridor/episodes.csv'),
                    ('再训练 100 万步', case, corridor_csv)]:
                avg, blocked, default = case_metrics(case_file); passages = read_rows(passage_file)
                passes = [sum(int(r['corridor_complete']) for r in passages if int(r['corridor_width'])==w) for w in (1,2)]
                table.append(f'| {bits} · {label} | {avg:.3f} | {blocked:.2f}% | {default} | {passes[0]}/8 · {passes[1]}/8 |')
            log = (run/bits/'metrics.jsonl').read_text(encoding='utf-8').splitlines()
            first, last = json.loads(log[0]), json.loads(log[-1])
            if last['event'] != 'complete' or last['steps'] != ck['steps']:
                raise ValueError(f'Incomplete training log for {bits}')
            provenance[bits] = dict(device=first['device'], training_seconds=last['seconds'],
                                    sha256=digest(target), parent_sha256=digest(parent), ancestor_sha256=ck['ancestor_checkpoint_sha256'],
                                    parent_total_steps=ck['parent_training_steps'], additional_steps=ck['steps'],
                                    total_steps=ck['parent_training_steps']+ck['steps'], seed=ck['seed'], learning_rate=ck['learning_rate'])
        (package/'manifest.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
        (package/'RESULTS.md').write_text('# 五车演示：百万步续训结果\n\n两个分支均从各自的 8 万步微调权重继续训练，重新建立 Adam；每条累计 200 万 + 8 万 + 100 万 = 308 万联合环境步。这里只导出两条训练的最后一步，不按演示成绩挑快照。\n\n'+'\n'.join(table)+'\n\n固定手绘训练图、自然开局、种子 10000–10007。受阻率按所有回合的受阻数除以可行前进数。会车另用两种固定夹具、每次 80 步。`111` 联合启用视野、意图和协调势，不是显式通行权规则。这里的交付是同图演示，不是未见地图成绩。每组的 JSON 可直接传给根目录 demo.ps1；两份 CSV 分别记录五车演示和会车夹具，权重来源见 manifest.json。\n', encoding='utf-8')
        package.rename(out)
    print(out/'RESULTS.md', flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT/'runs/traffic-demo-long')
    p.add_argument('--out', type=Path, default=ROOT/'checkpoints/traffic-demo')
    args=p.parse_args(); export(args.run.resolve(),args.out.resolve())
