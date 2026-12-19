from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
a=pd.read_csv(p/'crc/image_checks.csv')
b=pd.read_csv(p.parents[1]/'kaggle/01_audit_folds/output/folds.csv')
norm=lambda s:Path(s).stem.lower().replace(' ','_')
d=a.assign(key=a.name.map(norm)).merge(b.assign(key=b.stem.map(norm)),on='key',validate='one_to_one')
assert len(d)==9769
e=d[d.duplicated('sha256',keep=False)].copy()
print(len(e),'images',e.sha256.nunique(),'groups')
for col in ['cls','fold_P0','fold_P1','P2_split','P3_split']:
 m=e.groupby('sha256')[col].transform('nunique')>1
 print(col,sum(m),e[m].sha256.nunique())
print(e[e.groupby('sha256').cls.transform('nunique')>1].cls.value_counts())
e.sort_values('sha256')[['sha256','cls','stem','Original_Filename','fold_P0','fold_P1','group_id']].to_csv(p/'exact_duplicates.csv',index=False)
import numpy as np
from sklearn.metrics import f1_score
bad=set(e[e.groupby('sha256').cls.transform('nunique')>1].key)
keep=~b.stem.map(norm).isin(bad).values
for name in ['random','group10']:
 scores=[]
 for s in range(3):
  folder=p.parent/'kaggle-review-runs'/f'rld-review-{name}-s{s}'
  z=np.load(folder/'pooled_predictions.npz')
  assert np.array_equal(z['y'],b.label)
  scores.append(f1_score(z['y'][keep],z['prob'][keep].argmax(1),average='macro'))
 print(name,np.mean(scores))
print('unique hash pairs with differing perceptual hash',sum(e.groupby('sha256').phash.nunique()>1))
