"""Paired split contrasts and descriptive accuracy by size, from saved estimates."""
from pathlib import Path
import pandas as pd
from figure_style import BLUE, GREEN, GREY, PURPLE, VERM, configure, grid, plt, save_figure

out = Path(__file__).resolve().parents[1] / 'figures/visual'
def main():
    configure()
    w = pd.read_csv(out/'source/weighting_summary.csv')
    d = pd.read_csv(out/'source/group_size_accuracy.csv')
    models = ['ConvNeXtV2-T','Swin-T','ResNet-50']
    fig = plt.figure(figsize=(7.5,3.65))
    a = fig.add_axes([.15,.21,.31,.53])
    b = fig.add_axes([.585,.21,.39,.53])
    for x, title in [(.005,'a   Split gap by scoring rule'),(.524,'b   Split gap by group size')]:
        fig.text(x,.942,title,weight='bold',fontsize=9.6)
    for i,name in enumerate(models):
        for key,y,marker,color,label in [('image',i-.235,'o',BLUE,'Image'),('equal_group',i,'s',VERM,'Group'),('class_preserving',i+.235,'^',PURPLE,'Class totals')]:
            r=w[(w.model==name)&(w.weighting==key)].iloc[0]
            a.errorbar(r.gap,y,xerr=[[r.gap-r.gap_lo],[r.gap_hi-r.gap]],fmt=marker,
                       capsize=2.3,color=color,ms=5,lw=1.4,label=label if i==0 else None)
        rows=d[(d.model==name)&(d.group_size!='All')].iloc[:5]
        b.plot(range(5),100*rows.p0_minus_p1_accuracy,marker=['o','s','^'][i],
               color=[BLUE,GREEN,VERM][i],ls=['-','--','-.'][i],ms=[5,4.3,4.6][i],
               mfc=['white',GREEN,VERM][i],lw=1.45,label=name)
    a.set(yticks=range(3),yticklabels=models,ylim=(2.45,-.45),xlim=(0,.20),
          xticks=[0,.05,.10,.15,.20],xticklabels=['0','.05','.10','.15','.20'],xlabel='Macro-F1 difference')
    b.set(xticks=range(5),xticklabels=['1','2','3–5','6–10','>10'],xlabel='Photographs per group',
          ylabel='Accuracy gap (percentage points)',ylim=(-.6,20),yticks=[0,5,10,15,20])
    grid(a,'x'); grid(b,'y')
    a.tick_params(axis='y',length=0,labelsize=8.6)
    a.legend(loc='lower center',bbox_to_anchor=(.31,1.025),ncol=3,fontsize=8.7,columnspacing=.85,handletextpad=.2)
    b.legend(loc='lower center',bbox_to_anchor=(.43,1.025),ncol=3,handlelength=1.5,handletextpad=.25,columnspacing=.65,fontsize=8.7)
    save_figure(fig,out,'split_scores')
if __name__=='__main__':
    main()
