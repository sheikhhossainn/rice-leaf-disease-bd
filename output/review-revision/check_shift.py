from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.metrics import f1_score,confusion_matrix
root=Path(__file__).resolve().parents[2]
out=root/'paper/figures/data'
runs=Path(__file__).parent/'shift-recovery/runs'
d=pd.read_csv(root/'kaggle/01_audit_folds/output/folds.csv')
p3=d[d.P3_split=='train']
cols=['pool','groups','images','H','Bl','BS','LS','Tu','ShB']
def counts(name,t):
    return [name,t.group_id.nunique(),len(t),*np.bincount(t.label,minlength=6)]
rows=[counts('P3',p3)]
for k in range(5):
    rng=np.random.default_rng(k)
    keep=[]
    for c,n in enumerate(np.bincount(p3.label)):
        t=d[(d.fold_P1!=k)&(d.label==c)]
        a=0
        for g in rng.permutation(np.unique(t.group_id)):
            if a>=n:break
            keep.append(g);a+=(t.group_id==g).sum()
    s=d[d.group_id.isin(keep)]
    assert len(s)==json.loads((runs/f'ConvNeXtV2-T_P1small_f{k}_info.json').read_text())['n_train']
    rows.append(counts(k,s))
tab=pd.DataFrame(rows,columns=cols)
print(tab.to_string(index=False))
tab.to_csv(out/'matched_counts.csv',index=False)
scores=pd.read_csv(runs.parent/'shift_external.csv')
# Dataset order from EXT_SOURCES, sorted folder paths and folder counts from the saved log.
parts=[[(2,49),(1,74),(4,76),(5,64)],[(2,90),(1,198),(4,119),(5,219)],[(2,40),(3,40)],[(2,523),(0,1488),(1,779)]]
records=[]
for model in scores.model.unique():
    p=np.load(runs/(model.replace(' ','_')+'_ALL.npz'))['ext']
    base=np.zeros((len(d),6))
    for k in range(5):
        z=np.load(root/f'kaggle/11_models/output/runs/{model.replace(" ","_")}_f{k}.npz')
        base[z['te']]=z['prob']
    j=0
    for ds,part in zip(scores.dataset.unique(),parts):
        r=scores[(scores.dataset==ds)&(scores.model==model)].iloc[0]
        y=np.concatenate([np.repeat(c,n) for c,n in part])
        keys=np.unique(y)
        pred=keys[p[j:j+len(y),keys].argmax(1)]
        j+=len(y)
        idx=d.label.isin(keys)
        assert abs(f1_score(d.label[idx],keys[base[idx][:,keys].argmax(1)],average='macro')-r.f1_in_domain)<1e-7
        assert abs(f1_score(y,pred,average='macro')-r.f1_external)<1e-7,(ds,model)
        assert abs(np.mean(y==pred)-r.acc_external)<1e-7
        cm=confusion_matrix(y,pred,labels=keys)
        print(model,ds,cm.diagonal(),cm.sum(1))
        for a,b in np.ndindex(cm.shape):records.append([ds,model,keys[a],keys[b],cm[a,b]])
    assert j==len(p)
pd.DataFrame(records,columns=['dataset','model','folder','prediction','count']).to_csv(out/'external_confusions.csv',index=False)
q=np.load(root/'output/kaggle-review-runs/rld-review-group10-s0/pooled_predictions.npz')['prob']
for k in range(5):
    z=np.load(root/f'kaggle/11_models/output/runs/ConvNeXtV2-T_f{k}.npz')
    print(k,np.array_equal(q[z['te']],z['prob']))
print('mixed groups',sum(d.groupby('group_id').device.nunique()>1))

