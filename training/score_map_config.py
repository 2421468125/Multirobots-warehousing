"""Evaluate a local demo config as-is across episode seeds, without opening a window or training."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'visualization'))
from warehouse_live import LiveWarehouse


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=16)
    p.add_argument('--seed',type=int,default=81000)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.episodes<1 or not 0<=args.seed<=2**32-args.episodes: p.error('invalid episode seed range')
    torch.set_num_threads(1); sim=LiveWarehouse(args.config); delivered=[]
    try:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('x',newline='',encoding='utf-8') as f:
            keys=['env_id','checkpoint_steps','seed','step','deliveries','rate','avg_speed','avg_latency','conflict_rate',
                  'forward_attempts','eligible_forwards','blocked_forwards','blocked_per_eligible']
            station_keys=('arrived','waiting','active','delivered','returned','returning','mean_delivery_latency') if 'station' in sim.state() else ()
            writer=csv.DictWriter(f,fieldnames=keys+['station_'+k for k in station_keys]); writer.writeheader()
            for seed in range(args.seed,args.seed+args.episodes):
                sim.seed=seed
                state=sim.reset()
                while not state['done']: state=sim.step()
                row={k:state[k] for k in keys}
                row.update({'station_'+k:state['station'][k] for k in station_keys})
                writer.writerow(row); f.flush(); delivered.append(state['deliveries'])
    finally: sim.close()
    print(f'{args.episodes} episodes; mean deliveries = {mean(delivered):.3f}; nonzero = {sum(d>0 for d in delivered)}/{len(delivered)}; {args.out}')


if __name__=='__main__': main()
