"""Offline two-panel chart of throughput and blocking for the paired pretrained follow-up."""
import argparse
import csv
from pathlib import Path

from plot_transfer import GRID, INK, MUTED, FontProperties, plt


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('comparison',type=Path)
    p.add_argument('--font',type=Path,default=Path('C:/Windows/Fonts/msyh.ttc')); args=p.parse_args()
    with args.comparison.open(newline='',encoding='utf-8-sig') as f: data={(r['condition'],r['policy']):r for r in csv.DictReader(f)}
    idx=[(task,k) for task in ('confirmation','handdrawn-5') for k in ('parent','000','111')]
    labels=['新图 / 原权重','新图 / 微调 000','新图 / 微调 111','手绘图 / 原权重','手绘图 / 微调 000','手绘图 / 微调 111']
    font=FontProperties(fname=args.font); fig,axes=plt.subplots(1,2,figsize=(10.6,5.1),sharey=True)
    fig.subplots_adjust(left=.21,right=.95,bottom=.20,top=.73,wspace=.31)
    fig.text(.055,.935,'成熟策略再训练 8 万步：交付与阻塞',fontproperties=font,size=20,color=INK)
    fig.text(.055,.85,'同一份 200 万步 ACPPO；000、111 使用相同起点日程和追加预算。',fontproperties=font,size=11,color=MUTED)
    for ax,(key,scale,title) in zip(axes,[('deliveries_per_500',1,'团队交付 / 500 步（多为好）'),('blocked_per_eligible',100,'可行前进动作中受阻的比例（%，少为好）')]):
        xs=[float(data[i][key])*scale for i in idx]; ax.grid(axis='x',color=GRID); ax.set_axisbelow(True); ax.axhline(2.5,color=GRID,lw=.8)
        for i,v in enumerate(xs):
            ax.plot(v,i,marker='D' if i%3==2 else 'o',linestyle='none',color='#257de0',markeredgecolor='white',markersize=8)
            ax.annotate(f'{v:.2f}',(v,i),xytext=(7,0),textcoords='offset points',va='center',fontsize=9,color=INK)
        ax.set_xlim(0,max(xs)*1.23 or 1); ax.set_ylim(5.65,-.65); ax.set_yticks(range(6),labels,fontproperties=font); ax.set_title(title,loc='left',fontproperties=font,fontsize=11,pad=9)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.tick_params(length=0,pad=6,colors=MUTED)
    fig.text(.055,.075,'新图：8 张、4 台车、16 回合；手绘图：1 张、5 台车、8 回合。单一微调种子；只在各场景内比较。',fontproperties=font,fontsize=9,color=MUTED)
    fig.text(.055,.035,'数据来源：同目录 comparison.csv；受阻比例为所有回合的受阻总数 / 静态可行前进总数。',fontproperties=font,fontsize=9,color=MUTED)
    dest=args.comparison.with_name('traffic-refinement.png'); fig.savefig(dest,facecolor='white',dpi=160); plt.close(fig);print(dest)


if __name__=='__main__':main()
