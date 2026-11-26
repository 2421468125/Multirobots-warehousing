"""Render the on-disk cross-map experiment status and paired raw-delivery comparisons."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics


def events(path):
    if not path.is_file(): return []
    with path.open(encoding='utf-8') as f:
        # A live writer may not have finished/flushed its final line.
        return [json.loads(line) for line in f if line.endswith('\n') and line.strip()]


def rows(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def report(run):
    lines=['# 跨地图实验 · 本机数据','', '下表均按真实交付计。训练中的累计交付与冻结权重在独立地图上的成绩分开。','',
           '## 训练进度','','| 方法 | 环境步 | 训练累计交付 | 步/秒 | PyTorch 峰值预留 MiB |','|---|---:|---:|---:|---:|']
    failed=[e for e in events(run/'events.jsonl') if e.get('exit_code',0)!=0]
    for alg in ('seac','acppo','seac-sparse','acppo-sparse','seac-fixed','acppo-fixed'):
        logs=[r for r in events(run/alg/'metrics.jsonl') if 'env_steps_per_second' in r]
        if logs:
            r=logs[-1]; lines.append(f"| {alg} | {r['steps']:,} | {r['deliveries']:.0f} | {r['env_steps_per_second']:.1f} | {r['cuda_peak_reserved_mib']} |")
    for name,title in [('early-validation','早期验证：各方法与自身初始权重'),('mid-validation','30 万步变体与 200 万步旧策略：同一验证集（预算不同）'),('final-test','冻结的最终策略：同布局配对测试'),('ablation-validation','同等短预算验证：塑形和地图分布消融')]:
        p=run/name/'summary.csv'; lines+=['',f'## {title}','']
        if not p.exists() or not (p.parent/'manifest.json').exists():
            lines+=['尚无完整评估；不使用半成品 CSV 推断结果。']; continue
        lines+=['| 方法 | 地图集 | 机器人 | 回合数 | 交付/500步 | 至少交付一次的回合 |','|---|---|---:|---:|---:|---:|']
        for r in rows(p):
            lines.append(f"| {r['policy']} | {r['split']} | {r['robots']} | {r['episodes']} | {float(r['mean_deliveries_per_500']):.3f} | {float(r['fraction_episodes_with_delivery']):.1%} |")
        if name=='final-test':
            by_map=defaultdict(lambda:defaultdict(list))
            for r in rows(p.parent/'episodes.csv'):
                if r['split']=='test' and r['robots']=='4':
                    by_map[r['label']][r['map']].append(int(r['deliveries']))
            for alg in ('seac','acppo'):
                ds=[statistics.mean(v)-statistics.mean(by_map['single-absolute'][i]) for i,v in by_map[alg].items()]
                if ds: lines+=['',f"{alg} 对固定图原 SEAC，按未见地图平均：{sum(d>0 for d in ds)} 胜、{sum(d==0 for d in ds)} 平、{sum(d<0 for d in ds)} 负；每图平均差 {statistics.mean(ds):+.2f} 单/回合。"]
        lines+=['',f'[逐回合数据]({name}/episodes.csv) · [布局与种子协议]({name}/manifest.json)']
    lines+=['','每个训练条件只有一个训练种子。压力图六机器人是人数外推，原版四机器人策略对此不适用，并非零分。新策略使用订单调度信息和通信；与旧 SEAC 的差是整套方案的差。']
    for item in failed:
        lines+=['',f"运行失败：{item['finish']}，退出码 {item['exit_code']}；请查看对应日志。"]
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('run',type=Path)
    parser.add_argument('--save', action='store_true', help='update the generated RESULTS.md in the run directory')
    args=parser.parse_args(); text=report(args.run)
    if args.save:
        tmp=args.run/'RESULTS.md.tmp'; tmp.write_text(text,encoding='utf-8'); tmp.replace(args.run/'RESULTS.md')
    print(text)
