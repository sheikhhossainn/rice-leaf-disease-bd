"""Render the main exhibits and external recall figure from the paper bundle."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from PIL import Image
from figure_style import configure, save_figure, BLUE, VERM, grid, plt
configure()
p=Path(__file__).resolve().parents[1]
out=p/'figures/visual'
def read(name):return pd.read_csv(p/'figures/data'/f'{name}.csv')
def save(name):save_figure(plt.gcf(),out,name)
def rows(ax,n):
    ax.set_ylim(n-.5,-.5)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    grid(ax,'x')
    for i in range(0,n,2):ax.axhspan(i-.48,i+.48,color='#f0f5f8',zorder=-2)
def label(ax,x,y,s,**kw):ax.text(x,y,s,transform=ax.get_yaxis_transform(),va='center',**kw)
def head(ax,x,s):label(ax,x,-.94,s,weight='bold')
df=pd.read_csv(out/'source/folds.csv')
photos=out/'source/originals'
classes=['Healthy','Blast','Brown Spot','Leaf Smut','Rice Tungro','Sheath Blight']
gallery=pd.read_csv(photos/'gallery.csv')
def original(stem):return Image.open(photos/(stem+'.jpg')).convert('RGB')

# Distributions use the same population and class order as the reported scores.
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from figure_style import GREEN
from matplotlib.colors import LinearSegmentedColormap
ink, muted = '#192f40', '#475e70'
assert len(df)==df.stem.nunique()==9769
assert df.groupby('group_id').cls.nunique().max()==1
counts=df.groupby('cls').agg(images=('stem','size'),groups=('group_id','nunique')).loc[classes]
sizes=df.groupby('group_id').size()
assert counts.groups.sum()==len(sizes)==2198
dates=pd.crosstab(df.cls,df.date).loc[classes]
assert dates.shape==(6,13) and dates.sum(axis=1).equals(counts.images)
assert df.Original_Filename.str.match(r'IMG_?\d{8}').equals(df.device.eq('conv_IMG'))
assert df.Original_Filename.str.match(r'\d{8}_\d{6}').equals(df.device.eq('conv_DATE'))
sources=pd.crosstab(df.cls,df.device).loc[classes]
assert sources[['conv_IMG','conv_DATE','other']].sum().tolist()==[5023,4656,90]
bins=pd.cut(sizes,[0,1,2,5,10,np.inf],labels=['1','2','3–5','6–10','>10'])
distribution=sizes.groupby(bins,observed=True).agg(groups='size',images='sum')
assert tuple(distribution.loc['>10'])==(231,4713)
long=df.group_id.map(sizes).gt(10).groupby(df.cls).sum().loc[classes]
assert long.sum()==4713
shares=counts/counts.sum()*100
colors=[BLUE,VERM]
def clean(ax,axis):
    ax.spines[['left','bottom']].set_visible(False)
    ax.tick_params(length=0,pad=5,labelsize=8.8)
    grid(ax,axis)

# Align each original photograph with the two shares computed for that class.
fig=plt.figure(figsize=(7.55,4.35))
x0,width=.085,.91
pitch=width/6
side=pitch-.009
for j,(name,stem) in enumerate(gallery.set_index('cls').stem.loc[classes].items()):
    mid=x0+pitch*(j+.5)
    ax=fig.add_axes([mid-side/2,.729,side,side*7.55/4.35])
    ax.imshow(original(stem));ax.axis('off')
    fig.text(mid,.69,name,weight='bold',fontsize=9,va='center',ha='center')
ax=fig.add_axes([x0,.119,width,.511])
ax.set(xlim=(-.5,5.5),ylim=(0,26.7),yticks=range(0,26,5),xticks=[],ylabel='Share of total (%)')
clean(ax,'y')
ax.axhline(100/6,color=muted,dashes=(3,3),lw=.85,zorder=1)
for col,dx,c in zip(['images','groups'],[-.181,.181],colors):
    bars=ax.bar(np.arange(6)+dx,shares[col],.33,color=c,zorder=2)
    ax.bar_label(bars,labels=[f'{v:,}' for v in counts[col]],fontsize=8.8,padding=3,color=ink)
fig.legend(handles=[Patch(fc=colors[0],label='Photographs (9,769)'),
                    Patch(fc=colors[1],label='Capture groups (2,198)'),
                    Line2D([],[],color=muted,ls='--',lw=.95,label='Equal share (16.7%)')],
           loc='lower center',bbox_to_anchor=(.527,-.014),ncol=3,fontsize=9.1,
           columnspacing=1.8,handlelength=1.55,handletextpad=.5)
save('class_balance')

# Count concentration and the two acquisition variables used for holdouts.
fig=plt.figure(figsize=(7.65,5.98))
def heading(x,y,s):
    fig.text(x,y,s,fontsize=10,weight='bold',color=ink)
heading(.002,.965,'a   Sequence length')
heading(.53,.965,'b   Images in groups of more than ten')
heading(.002,.448,'c   Capture date within each class')
heading(.756,.448,'d   Source B share')
ax=fig.add_axes([.072,.577,.399,.297])
clean(ax,'x')
ax.set(xlim=(0,57),ylim=(4.55,-.55),yticks=range(5),yticklabels=distribution.index,
       xticks=range(0,51,10),xlabel='Share of total (%)',ylabel='Images per group')
for col,dx,c in zip(['images','groups'],[-.18,.18],colors):
    bars=ax.barh(np.arange(5)+dx,100*distribution[col]/distribution[col].sum(),.30,color=c)
    ax.bar_label(bars,fmt='%.1f',fontsize=8.2,padding=2)
fig.legend(handles=[Patch(fc=c,label=k) for k,c in zip(['Photographs','Groups'],colors)],
           loc='center',bbox_to_anchor=(.248,.918),ncol=2,fontsize=8.8,handlelength=1.25,handletextpad=.5)
ax=fig.add_axes([.66,.577,.333,.297])
clean(ax,'x')
ax.set(xlim=(0,76),ylim=(5.55,-.55),yticks=range(6),yticklabels=classes,
       xticks=[0,20,40,60],xlabel='Share of class images (%)')
avg=long.sum()/len(df)*100
ax.axvline(avg,ls='--',color=muted,lw=1)
fig.text(.66+.333*avg/76,.905,f'All classes  {avg:.1f}%',ha='center',fontsize=8.8,color=muted)
for j,v in enumerate(long/counts.images*100):
    ax.plot([0,v],[j,j],lw=2.3,color='#a1bfce')
    ax.plot(v,j,'o',color=BLUE,ms=6)
    ax.text(v+3 if v>avg else v-3,j,f'{v:.1f}',ha='left' if v>avg else 'right',
            va='center',fontsize=8.6,bbox=dict(fc='white',ec='none',pad=1.3))
ax=fig.add_axes([.13,.144,.586,.261])
values=dates.div(counts.images,axis=0).to_numpy()*100
cmap=LinearSegmentedColormap.from_list('date',['#eef5fa','#92c4df','#377aa4','#0d426b'])
hm=ax.pcolormesh(np.ma.masked_equal(values,0),cmap=cmap,vmin=0,vmax=60,edgecolors='white',lw=1)
ax.set(xticks=np.arange(13)+.5,xticklabels=[f'{d.day} {d:%b}' for d in pd.to_datetime(dates.columns)],
       yticks=np.arange(6)+.5,yticklabels=classes,ylim=(6,0))
plt.setp(ax.get_xticklabels(),rotation=45,ha='right',rotation_mode='anchor')
ax.tick_params(length=0,pad=5,labelsize=8.7)
for sp in ax.spines.values():sp.set_visible(False)
for j,k in enumerate(values.argmax(axis=1)):
    ax.text(k+.5,j+.5,f'{values[j,k]:.0f}',ha='center',va='center',fontsize=8.3,weight='bold',
            color='white' if values[j,k]>36 else ink)
cb=fig.colorbar(hm,cax=fig.add_axes([.35,.013,.33,.019]),orientation='horizontal',ticks=[0,15,30,45,60])
cb.solids.set_edgecolor('face')
cb.ax.tick_params(length=0,labelsize=8.4,pad=2);cb.outline.set_visible(False)
fig.text(.125,.014,'Share of class images (%)',fontsize=8.7,va='center')
ax=fig.add_axes([.756,.144,.231,.261])
clean(ax,'x')
ax.set(ylim=(5.5,-.5),xlim=(0,110),yticks=[],xticks=[0,50,100],xlabel='Within class (%)')
bars=ax.barh(np.arange(6),sources.conv_DATE/counts.images*100,.58,color=GREEN)
ax.bar_label(bars,fmt='%.1f',fontsize=8.6,padding=3)
save('sequence_profile')

def bare(ax):
    ax.tick_params(length=0)
    for sp in ax.spines.values():sp.set_visible(False)
def heat(ax,a,limit=1):
    ax.imshow(a,aspect='auto',vmin=0,vmax=limit,cmap='Blues')
    bare(ax)
    for y in np.arange(.5,len(a)-1):ax.axhline(y,color='white',lw=.8)
    for x in np.arange(.5,a.shape[1]-1):ax.axvline(x,color='white',lw=.8)
fig=plt.figure(figsize=(7.25,3.42))
ax=fig.add_axes([.18,.22,.80,.74])
cm=read('confusion_best').pivot(index='y',columns='x',values='rate').values
ax.imshow(cm,vmin=0,vmax=1,cmap='Blues',aspect='auto')
for i,j in np.ndindex(cm.shape):
    ax.text(j,i,f'{cm[i,j]:.2f}',ha='center',va='center',color='white' if cm[i,j]>.54 else 'black')
ax.set(yticks=range(6),yticklabels=classes,xticks=range(6),xticklabels=[k.replace(' ','\n') for k in classes],xlabel='Predicted class',ylabel='Folder label')
ax.add_patch(plt.Rectangle((1.5,2.5),1,1,fill=False,ec=VERM,lw=2))
save('errors')
fig=plt.figure(figsize=(7.25,4.35))
ax=fig.add_axes([.457,.04,.535,.835])
a=read('external_confusions')
models=['ConvNeXtV2-T','Swin-T','ResNet-50','DINOv2 ViT-S']
mat=[];data=[];breaks=[]
for name,(_,b) in zip(['Dhan field','Dhan white','UCI','RDID'],a.groupby('dataset',sort=False)):
    breaks.append(len(mat))
    for k,t in b.groupby('folder'):
        v=t.groupby('model')['count'].sum().reindex(models)
        assert v.nunique()==1 and v.min()>0
        data.append([name if len(mat)==breaks[-1] else '',classes[k],str(v.iloc[0])])
        mat.append(t[t.prediction==k].set_index('model')['count'].reindex(models).values/v.values)
mat=np.array(mat);assert np.isfinite(mat).all()
heat(ax,mat);ax.set(xticks=[],yticks=[])
for i,vals in enumerate([['Test set','Class','n']]+data):
    for j,x in enumerate([-.846,-.525,-.04]):
        label(ax,x,i-1,vals[j],ha='right' if j==2 else 'left',weight='bold' if i==0 or j==0 else 'normal',fontsize=8.2)
for i,n in enumerate(['ConvNeXt\nV2-T','Swin-T','ResNet-50','DINOv2\nViT-S']):
    ax.text(i,-1.05,n,ha='center',va='center',weight='bold',fontsize=8)
for i,j in np.ndindex(mat.shape):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',color='white' if mat[i,j]>.55 else '#162e42',fontsize=8.6)
for y in breaks:ax.axhline(y-.5,xmin=-.85,xmax=1,color='#7f97a9',lw=.75,clip_on=False)
save('external_recall')
