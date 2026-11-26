"""Write an external synthetic order timetable, not an on-delivery replenishment policy."""
import argparse
import json
from pathlib import Path
from random import Random


def catalog(path):
    rows=path.read_text(encoding='utf-8-sig').splitlines()
    return {(x,y) for y,row in enumerate(rows) for x,cell in enumerate(row) if cell.lower()=='x'}


def timetable(cells, horizon, interval, seed):
    if not cells or min(horizon,interval)<1:
        raise ValueError('Need at least one compatible initial rack, a positive horizon and interval')
    rng=Random(seed)
    cells=sorted(cells,key=lambda xy:(xy[1],xy[0]))
    # Four opening orders. One scheduled arrival per interval, two during the middle rush.
    # Sampling with replacement allows two customers to request stock on the same rack.
    times=[0]*4
    for t in range(interval,horizon,interval):
        times.extend([t]*(2 if horizon//3<=t<2*horizon//3 else 1))
    return [dict(id=f'P{i:03}',step=t,shelf_at_start=list(rng.choice(cells))) for i,t in enumerate(times,1)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('maps',type=Path,nargs='+',help='only use rack locations common to all these maps')
    p.add_argument('--horizon',type=int,default=600);p.add_argument('--interval',type=int,default=25)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    orders=timetable(set.intersection(*(catalog(path) for path in args.maps)),args.horizon,args.interval,args.seed)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf-8') as f:
        # One editable row per order, sorted by arrival step.
        f.write('[\n'+',\n'.join('  '+json.dumps(o,ensure_ascii=False) for o in orders)+'\n]\n')
    print(f'{len(orders)} scheduled orders; last arrival at step {orders[-1]["step"]}; {args.out}')


if __name__=='__main__': main()
