"""Plot the primary traffic screen from completed summary.csv. No training environment required."""
import argparse
import csv
from pathlib import Path

from plot_transfer import GRID, INK, MUTED, FontProperties, budget_text, plt


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('summary',type=Path)
    p.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/msyh.ttc')); args=p.parse_args()
    with args.summary.open(encoding='utf-8-sig',newline='') as f:
        rows=sorted((r for r in csv.DictReader(f) if r['stage']=='primary-test' and r['N']=='4' and r['Q']=='4'),key=lambda r:r['modules'])
    if [r['modules'] for r in rows]!=[f'{i:03b}' for i in range(8)]: p.error('expected completed, balanced eight-group primary screen')
    if len({(r['training_steps'],r['maps'],r['episodes'],r['training_seeds']) for r in rows})!=1: p.error('mixed budgets or replication')
    fp=FontProperties(fname=args.font); fig,axes=plt.subplots(1,2,figsize=(10.0,5.3),sharey=True)
    fig.subplots_adjust(left=.18,right=.955,bottom=.22,top=.73,wspace=.29)
    fig.text(.055,.94,'拥堵控制：多送货，还是少重试？',fontproperties=fp,fontsize=20,color=INK)
    r=rows[0]; fig.text(.055,.86,f"每组 {budget_text(int(r['training_steps']))} · {r['maps']} 张测试图 / 每组 {r['episodes']} 个配对回合 · 4 台车 / 4 个请求",fontproperties=fp,fontsize=11,color=MUTED)
    labels=['000  基线','001  C','010  I','011  I+C','100  V','101  V+C','110  V+I','111  完整组']
    for ax,(field,title) in zip(axes,[('deliveries_per_500','真实交付 / 500 步（多为好）'),('repeat_per_100_robot_steps','重复受阻 / 100 机器人步（少为好）')]):
        vals=[float(r[field]) for r in rows]; ax.grid(axis='x',color=GRID); ax.set_axisbelow(True)
        ax.axvline(vals[0],color=MUTED,linestyle='--',linewidth=1)
        for i,v in enumerate(vals): ax.plot(v,i,marker='D' if i==7 else 'o',markersize=8,color='#257de0',markeredgecolor='white',linestyle='none')
        ax.set_xlim(0,max(vals)*1.12 or 1); ax.set_ylim(7.6,-.65); ax.set_title(title,loc='left',fontproperties=fp,fontsize=11,color=INK,pad=10)
        ax.set_yticks(range(8),labels,fontproperties=fp); ax.tick_params(length=0,colors=MUTED,pad=5)
        for spine in ax.spines.values(): spine.set_visible(False)
    fig.text(.055,.09,'V 视野与通道宽度　 I 占格意图　 C 团队势函数　｜　虚线为 000 基线；两列使用各自单位。',fontproperties=fp,fontsize=9,color=MUTED)
    fig.text(.055,.045,f"来源：summary.csv / primary-test；训练种子数 {r['training_seeds']}，不作显著性结论。",fontproperties=fp,fontsize=9,color=MUTED)
    dest=args.summary.with_name('traffic-screen.png'); fig.savefig(dest,dpi=160,facecolor='white'); plt.close(fig); print(dest)


if __name__=='__main__': main()
