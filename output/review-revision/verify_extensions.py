"""Read-only checks on Kaggle outputs. Save only verified results, never change the typeset paper."""
import time,json,sys
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import f1_score
b=Path(__file__).resolve().parent
root=b.parents[1]
out=root/'output/kaggle-extension'
d=pd.read_csv(root/'kaggle/01_audit_folds/output/folds.csv')
old=root/'output/kaggle-review-runs'
scores=pd.read_csv(root/'kaggle/13_robustness/output/seed_runs.csv')
bad=pd.read_csv(b/'conflicts.csv')
w=1/d.groupby('group_id').stem.transform('size').values
def check(folder,model,protocol,i):
 a=json.loads((folder/'configuration.json').read_text())
 assert a['seed']==i and a['protocol']==protocol and not a['smoke'] and a['folds']==list(range(5))
 m=pd.read_csv(folder/'review_manifest.csv')
 fields=['cls','stem','label','group_id','fold_P0','fold_P1']
 assert d[fields].equals(m[fields])
 z=np.load(folder/'pooled_predictions.npz')
 p=z['prob']
 assert p.shape==(9769,6) and np.array_equal(z['y'],d.label)
 assert np.isfinite(p).all() and np.min(p)>=0 and np.allclose(p.sum(1),1,atol=1e-5)
 if protocol=='random':assert m.fold_P0.equals(m.fold_review)
 else:
  assert m.groupby('review_group').fold_review.nunique().max()==1
  if protocol=='crossclass':
   assert m.groupby('group_id').review_group.nunique().max()==1
   u=bad.merge(m[['stem','review_group']],on='stem',validate='one_to_one')
   assert len(u)==16 and u.groupby('sha256').review_group.nunique().max()==1
  elif protocol=='group2':
   assert m.review_group.nunique()==3799 and m.groupby('review_group').group_id.nunique().max()==1
 for f in range(5):
  r=np.load(folder/f'runs/roles_f{f}.npz')
  tr,v,t=[r[k] for k in ['train','validation','test']]
  assert np.array_equal(np.sort(np.r_[tr,v,t]),np.arange(len(m)))
  assert np.array_equal(np.sort(t),np.flatnonzero(m.fold_review==f))
  if protocol=='random':
   base=np.load(old/f'rld-review-random-s{i}/runs/roles_f{f}.npz')
   for k in ['train','validation','test']:assert np.array_equal(r[k],base[k])
  else:
   gs=[set(m.review_group.iloc[x]) for x in [tr,v,t]]
   assert sum(map(len,gs))==m.review_group.nunique()
  info=json.loads((folder/f'runs/{protocol}_s{i}_f{f}_info.json').read_text())
  assert info['model']==model and info['fold']==f
  assert abs(info['test_macro_f1']-f1_score(d.label.iloc[t],p[t].argmax(1),average='macro'))<1e-5
 base=scores[(scores.model==model)&(scores.seed==i)].macro_f1.item()
 val=f1_score(d.label,p.argmax(1),average='macro')
 return dict(model=model,protocol=protocol,seed=i,macro_f1=val,group_weighted=f1_score(d.label,p.argmax(1),average='macro',sample_weight=w),p1=base,difference=val-base,groups=m.review_group.nunique())
def process(s):
 rows=[]
 for name in s['done']:
  a=name.removeprefix('rld-review-')
  model='ResNet-50' if a.startswith('resnet') else 'Swin-T' if a.startswith('swin') else 'ConvNeXtV2-T'
  rows.append(check(out/name,model,a.split('-')[-2],int(a[-1])))
 if rows:
  df=pd.DataFrame(rows)
  df.to_csv(out/'verified_scores.csv',index=False)
  assert not df.duplicated(['model','protocol','seed']).any()
  means=df.groupby(['model','protocol']).filter(lambda a:len(a)==3).groupby(['model','protocol'])[['macro_f1','group_weighted','p1','difference']].mean().reset_index()
  means.to_csv(out/'three_seed_means.csv',index=False)
  print(df.to_string(index=False),flush=True)
if __name__=='__main__':
 print('Baseline self-check',check(old/'rld-review-random-s0','ConvNeXtV2-T','random',0),flush=True)
 state=out/'state.json'
 if not state.exists():state=out/'state_snapshot.json'
 last=None
 while True:
  try:s=json.loads(state.read_text())
  except json.JSONDecodeError:time.sleep(3);continue
  if s['done']!=last:
   process(s);last=s['done']
  if s['errors'] or not(s['active'] or s['queue']) or '--watch' not in sys.argv:break
  time.sleep(90)
