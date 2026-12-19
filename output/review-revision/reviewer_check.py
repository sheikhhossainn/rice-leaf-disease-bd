"""Recompute the E1 point estimates and a post hoc equal-group sensitivity."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
root = out.parents[1]
runs = out.parent / "kaggle-review-runs"
d = pd.read_csv(root / "kaggle/01_audit_folds/output/folds.csv")
g = d.group_id.to_numpy()
w = 1 / d.groupby("group_id").stem.transform("size").to_numpy()
names = ["random", "random_groupval", "group10", "group60"]
rows = []
predictions = {}
for name in names:
    for seed in range(3):
        path = runs / f"rld-review-{name.replace('_','-')}-s{seed}"
        m = pd.read_csv(path / "review_manifest.csv")
        assert d[["cls","stem","group_id","label"]].equals(m[["cls","stem","group_id","label"]])
        z = np.load(path / "pooled_predictions.npz")
        assert np.array_equal(z["y"],d.label)
        pred = z["prob"].argmax(1)
        predictions[name,seed] = pred
        fit = pool = 0
        for f in range(5):
            r = np.load(path / f"runs/roles_f{f}.npz")
            tr,va,te = r["train"],r["validation"],r["test"]
            assert np.array_equal(np.sort(np.r_[tr,va,te]),np.arange(len(d)))
            assert np.array_equal(np.sort(te),np.flatnonzero(m.fold_review==f))
            fit += np.isin(g[te],g[tr]).sum()
            pool += np.isin(g[te],g[np.r_[tr,va]]).sum()
        rows.append([name,seed,fit,pool,f1_score(d.label,pred,average="macro"),
                     f1_score(d.label,pred,average="macro",sample_weight=w)])
df = pd.DataFrame(rows,columns=["protocol","seed","fit_overlap_10s","pool_overlap_10s","image_f1","equal_group_f1"])
df.to_csv(out / "reviewer_check.csv",index=False)
means = df.groupby("protocol",sort=False).mean()
print(means.to_string())
assert m.groupby("group_id").review_group.nunique().max()==1
ids = np.unique(m.review_group,return_inverse=True)[1]
n = ids.max()+1
draws = np.random.default_rng(20261211).multinomial(n,np.ones(n)/n,size=2000)
for weight in [np.ones(len(g)),w]:
    difference = np.zeros(len(draws))
    for name,sign in [("random",1),("group10",-1)]:
        for seed in range(3):
            cm = np.zeros((n,6,6))
            np.add.at(cm,(ids,d.label.values,predictions[name,seed]),weight)
            b = np.einsum("ij,jkl->ikl",draws,cm)
            difference += sign*(2*b.diagonal(axis1=1,axis2=2)/(b.sum(1)+b.sum(2))).mean(1)/3
    print("Random minus grouped 95% CI",np.quantile(difference,[.025,.975]))
p3 = d[d.P3_split=="train"]
a,b = next(GroupShuffleSplit(1,test_size=.1,random_state=0).split(p3,groups=p3.group_id))
print("P3 seed 0 fitting and validation",len(a),len(b),[sum(p3.iloc[i].cls=="Sheath Blight") for i in [a,b]])
mpl.rcParams.update({"svg.fonttype":"none","pdf.fonttype":42,"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False})
fig,ax=plt.subplots(figsize=(7.1,3.05))
fig.subplots_adjust(left=.333,right=.97,top=.81,bottom=.23)
ax.set_xlim(.675,.935)
ax.set_ylim(-.52,3.5)
ax.set_yticks([3,2,1,0],["Random / random","Random / grouped (10 s)","Grouped / grouped (10 s)","Grouped / grouped (60 s)"])
ax.tick_params(axis="y",length=0,pad=9)
ax.set_xlabel("Pooled macro-F1")
ax.grid(axis="x",color="#dddddd",lw=.6)
for i,name in enumerate(names):
    scores=df.loc[df.protocol==name,"image_f1"]
    for j,x in enumerate(scores):
        ax.scatter(x,3-i+(.28,.14,-.16)[j],color="#0072B2",s=12,label="Individual seeds" if i==j==0 else None,zorder=3)
    ax.scatter(scores.mean(),3-i,color="#222222",s=36,marker="D",edgecolor="white",linewidth=.6,zorder=4,label="Mean" if i==0 else None)
    ax.text(scores.max()+.009,3-i,f"{scores.mean():.3f}",va="center",weight="bold")
fig.text(.025,.87,"Outer test / inner validation",weight="bold")
ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=2,frameon=False)
for ext in ["svg","png","pdf"]:
    fig.savefig(out / ("split_comparison."+ext),dpi=200)
