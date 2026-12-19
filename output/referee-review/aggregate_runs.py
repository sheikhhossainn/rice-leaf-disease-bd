"""Aggregate only complete production runs, with conditional cluster-bootstrap contrasts."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.metrics import f1_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/kaggle-review-runs'
manifest=pd.read_csv(ROOT/'kaggle/01_audit_folds/output/folds.csv')
rows=[];preds={}
for folder in sorted(OUT.glob('rld-review-*')):
 path=folder/'pooled_predictions.npz'
 if not path.exists():continue
 z=np.load(path);p=z['prob'];y=z['y']
 assert p.shape==(len(manifest),6) and np.array_equal(y,manifest.label.values)
 cfg=json.loads((folder/'configuration.json').read_text())
 assert not cfg['smoke']
 name=cfg['protocol'];seed=cfg['seed']
 preds[name,seed]=p.argmax(1)
 rows.append(dict(protocol=name,seed=seed,macro_f1=f1_score(y,p.argmax(1),average='macro',labels=range(6)),accuracy=(p.argmax(1)==y).mean()))
pd.DataFrame(rows).to_csv(OUT/'completed_scores.csv',index=False)
if not rows:raise SystemExit('No complete production runs yet')
print(pd.DataFrame(rows).to_string(index=False))
# Group60 supplies a conservative common dependence unit for matched protocol comparisons.
paths=list(OUT.glob('rld-review-group60-s*/review_manifest.csv'))
if paths:
 d=pd.read_csv(paths[0]);_,gi=np.unique(d.review_group,return_inverse=True);G=gi.max()+1
 rng=np.random.default_rng(20261211);B=2000
 weights=rng.multinomial(G,np.ones(G)/G,size=B)
 def macro_from_confusion(c):
  tp=np.diagonal(c,axis1=-2,axis2=-1)
  den=c.sum(axis=-1)+c.sum(axis=-2)
  return np.divide(2*tp,den,out=np.zeros_like(tp,dtype=float),where=den!=0).mean(axis=-1)
 grouped={}
 for key,pred in preds.items():
  c=np.zeros((G,6,6),dtype=np.int32)
  np.add.at(c,(gi,y,pred),1)
  grouped[key]=c
 comparisons=[]
 for a,b in [('random','group10'),('random_groupval','group10'),('random','random_groupval'),('group60','group10')]:
  seeds=[s for s in range(3) if (a,s) in preds and (b,s) in preds]
  if len(seeds)!=3:continue
  observed=np.mean([macro_from_confusion(grouped[a,s].sum(axis=0))-macro_from_confusion(grouped[b,s].sum(axis=0)) for s in seeds])
  bs=np.mean([macro_from_confusion(np.einsum('bg,gij->bij',weights,grouped[a,s]))-macro_from_confusion(np.einsum('bg,gij->bij',weights,grouped[b,s])) for s in seeds],axis=0)
  comparisons.append(dict(a=a,b=b,seeds=seeds,delta=float(observed),ci=np.quantile(bs,[.025,.975]).tolist(),uncertainty='Conditional on fitted runs, bootstrap over 60-second groups; excludes population seed variation'))
 (OUT/'protocol_contrasts.json').write_text(json.dumps(comparisons,indent=2))
