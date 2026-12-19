from pathlib import Path
import numpy as np,pandas as pd,re

base=Path(__file__).resolve().parent
runs=base.parent/'kaggle-review-runs'
d=pd.read_csv(base.parents[1]/'kaggle/01_audit_folds/output/folds.csv')
m=pd.read_csv(runs/'rld-review-group60-s0/review_manifest.csv')
assert (m.stem==d.stem).all() and m.groupby('group_id').review_group.nunique().max()==1
ids=pd.factorize(m.review_group,sort=True)[0]
n=max(ids)+1
draws=np.random.default_rng(20261211).multinomial(n,np.ones(n)/n,size=2000)
draws=np.vstack([np.ones(n),draws])
w=1/d.groupby('group_id').stem.transform('size').values
assert d.groupby('group_id').cls.nunique().max()==1
fixed=w*d.groupby('cls').stem.transform('size').values/d.groupby('cls').group_id.transform('nunique').values
assert np.allclose(np.bincount(d.label,weights=fixed),np.bincount(d.label))
vals=[]
def report(label,x):print(label,round(x[0],6),np.quantile(x[1:],[.025,.975]))
for name in ['random','group10','group60']:
    cm=np.zeros((n,3,3,6,6))
    for seed in range(3):
        p=runs/f'rld-review-{name}-s{seed}'
        a=pd.read_csv(p/'review_manifest.csv')
        z=np.load(p/'pooled_predictions.npz')
        assert a[['cls','stem','label']].equals(d[['cls','stem','label']]) and np.array_equal(z['y'],d.label)
        assert np.allclose(z['prob'].sum(1),1,atol=.0001)
        for j,wt in enumerate([1,w,fixed]):
            np.add.at(cm[:,seed,j],(ids,d.label.values,z['prob'].argmax(1)),wt)
    b=(draws@cm.reshape(n,-1)).reshape(-1,3,3,6,6)
    v=(2*b.diagonal(axis1=-2,axis2=-1)/(b.sum(-1)+b.sum(-2))).mean((1,3))
    vals.append(v)
    report(name+' fixed',v[:,2]); report(name+' image',v[:,0]); report(name+' equal',v[:,1]); report(name+' weighting change',v[:,1]-v[:,0])
diff=vals[0]-vals[1]
report('image gap',diff[:,0]);report('equal gap',diff[:,1]);report('gap reduction',diff[:,0]-diff[:,1])
report('fixed gap',diff[:,2])
report('image minus fixed',diff[:,0]-diff[:,2])
report('fixed minus equal',diff[:,2]-diff[:,1])
