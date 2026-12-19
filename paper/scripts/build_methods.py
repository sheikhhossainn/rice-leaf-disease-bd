"""The paired evaluation pathway, drawn from the training archive."""
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle,Polygon
from figure_style import configure,plt,save_figure,BLUE,GREEN,VERM,PURPLE,grid

OUT=Path(__file__).resolve().parents[1]/'figures/visual'
S=OUT/'source'
W,H=760,862
ink,slate,rule='#192f40','#476275','#bed0d9'

def build():
    configure()
    fig=plt.figure(figsize=(W/100,H/100))
    def axes(x,y,w,h):
        return fig.add_axes((x/W,1-(y+h)/H,w/W,h/H))
    a=axes(0,0,W,H)
    a.set(xlim=(0,W),ylim=(H,0));a.axis('off')
    def text(x,y,s,size=9.3,c=ink,b=False,align='center'):
        a.text(x,y,s,ha=align,va='center',fontsize=size,color=c,weight='bold' if b else 'normal')
    def line(x,y,u,v,c=rule,w=.8):
        a.plot([x,u],[y,v],lw=w,color=c)
    def arrow(x,y,u,v):
        a.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1,color=slate,shrinkA=0,shrinkB=0))
    def title(y,s):
        if y>20: line(0,y-21,W,y-21)
        text(1,y,s,10.8,ink,True,'left')
    def photo(x,y,d,name):
        ax=axes(x,y,d,d)
        with Image.open(S/'originals'/name) as im: ax.imshow(im)
        ax.axis('off')
    df=pd.read_csv(S/'folds.csv')
    seq=pd.read_csv(S/'method_example.csv',parse_dates=['dt']).sort_values('dt')
    assert set(seq.stem)==set(df[df.group_id==488].stem)
    assert seq.iloc[0].p0_f0=='train' and seq.iloc[-1].p0_f0==seq.iloc[-1].p1_f0=='test'
    title(10,'a   Capture audit and fold assignment')
    for j,(s,col) in enumerate([('Fit',GREEN),('Validation','#c47a32'),('Test',BLUE)]):
        x=[500,560,683][j]
        a.add_patch(Rectangle((x,5),13,10,fc=col))
        text(x+19,10,s,9,ink,False,'left')
    dates=df.groupby('date').size()
    text(87,47,'9,769 photographs',9.6,ink,True)
    for i,n in enumerate(dates):
        h=67*n/dates.max()
        a.add_patch(Rectangle((6+12.6*i,129-h),10,h,fc=BLUE))
    line(5,129,169,129)
    text(79,144,'13 dates',9,slate)
    text(79,175,'2,198 groups',9.6,ink,True)
    arrow(182,97,222,97)
    for j,r in enumerate(seq.itertuples()):
        x=254+j*85
        photo(x,35,80,r.stem+'.jpg')
        text(x+40,128,'+%d s'%int((r.dt-seq.dt.iloc[0]).total_seconds()),8.8,slate)
        for k,role in enumerate([r.p0_f0,r.p1_f0]):
            col={'train':GREEN,'validation':'#c47a32','test':BLUE}[role]
            a.add_patch(Rectangle((x,145+24*k),80 if k==0 or j==5 else 85,11,fc=col))
    text(241,150,'P0  Random',9.1,ink,True,'right')
    text(241,174,'P1  Grouped',9.1,ink,True,'right')
    title(219,'b   Image preprocessing and augmentation')
    for x,y,d,name,cap in [(3,246,113,'brown_spot_1513.jpg','1,024 px'),(159,257,91,'loaded_1513.png','256 px')]:
        photo(x,y,d,name);text(x+d/2,376,cap,9.1,slate)
    arrow(124,302,151,302)
    
    arrow(260,302,302,302)
    for i in range(3): photo(313+98*i,257,94,f'input_1513_{i}.png')
    text(457,376,'1513 · three training draws at 224 px',9.3,GREEN,True)
    line(623,248,623,383)
    photo(650,257,94,'input_1518_0.png')
    text(697,376,'1518 · test',9.3,BLUE,True)
    title(423,'c   Fine-tuning and checkpoint selection')
    hist=pd.read_csv(S/'pipeline_trace.csv')
    text(216,455,'Blocks per stage',9.3,slate,True)
    text(604,455,'Validation macro-F1',9.3,slate,True)
    plot=axes(484,479,265,128)
    for i,(m,blocks,col,marker) in enumerate([('ConvNeXtV2-T',[3,3,9,3],BLUE,'o'),('Swin-T',[2,2,6,2],GREEN,'s'),('ResNet-50',[3,4,6,3],VERM,'^')]):
        y=503+i*57
        text(1,y,m,9.2,col,True,'left')
        for j,n in enumerate(blocks):
            x=146+j*72
            side=[36,30,25,20][j]
            for k in range(n):
                u=x+3*k;v=y+side/2-1.6*k+2
                pts=[(u,v),(u+side*.62,v-6),(u+side*.62,v-side-6),(u,v-side)]
                a.add_patch(Polygon(pts,fc=col,ec='white',lw=.55))
            text(x+side*.62+3*n+7,y,str(n),9.2,col,True)
            if j<3:line(x+52,y,x+65,y)
        h=hist[hist.model==m]
        assert len(h)==12
        best=h.loc[h.val_f1.idxmax()]
        plot.plot(h.epoch,h.val_f1,color=col,lw=1.45,ls=['-','--','-.'][i])
        plot.scatter(best.epoch,best.val_f1,s=[94,30,42][i],marker=marker,color=col,edgecolor='white',lw=.65,zorder=4)
    plot.set(xticks=[1,3,6,9,12],yticks=[.2,.4,.6,.8],ylim=(.19,.875),xlim=(.6,12.4),xlabel='Epoch')
    grid(plot)
    title(681,'d   Held-out predictions and paired scoring')
    probs=pd.read_csv(S/'pipeline_test.csv')
    text(1,711,'Class probability · 1518',9.3,ink,True,'left')
    for x,col,s in [(225,BLUE,'P0'),(278,GREEN,'P1')]:
        a.add_patch(Rectangle((x,705),14,11,fc=col))
        text(x+20,711,s,9,ink,True,'left')
    p=axes(116,731,231,96)
    for k,key in enumerate(['P0','P1']):
        p.barh(np.arange(6)+(-.19 if not k else .19),probs[key],height=.36,color=[BLUE,GREEN][k])
    p.set(yticks=range(6),yticklabels=probs.cls,xticks=[0,.25,.5,.75,1],xlim=(0,1),ylim=(5.55,-.55))
    p.tick_params(axis='y',length=0);grid(p,'x')
    arrow(365,781,406,781)
    text(581,711,'Pooled macro-F1 · five folds, three seeds',9.3,ink,True)
    w=pd.read_csv(S/'weighting_summary.csv')
    w=w[w.model=='ConvNeXtV2-T'].set_index('weighting').loc[['image','equal_group','class_preserving']]
    q=axes(540,731,208,96)
    for j,(_,r) in enumerate(w.iterrows()):
        q.plot([r.P1,r.P0],[j,j],color=rule,lw=2.4)
        for v,col in [(r.P0,BLUE),(r.P1,GREEN)]:
            q.plot(v,j,'o',color=col,ms=5.8)
    q.set(xlim=(.7,.915),xticks=[.70,.75,.80,.85,.90],yticks=range(3),
          yticklabels=['Image','Equal group','Fixed class totals'],ylim=(2.55,-.55))
    q.tick_params(axis='y',length=0);grid(q,'x')
    save_figure(fig,OUT,'capture_evaluation')
if __name__=='__main__':build()

