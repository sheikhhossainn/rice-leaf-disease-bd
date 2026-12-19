"""Three-seed exploratory contrasts. Run audit_extensions.py first."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/kaggle-extension'
OLD=ROOT/'output/kaggle-review-runs'
D=pd.read_csv(ROOT/'kaggle/01_audit_folds/output/folds.csv')
Y=D.label.to_numpy()
AUD=pd.read_csv(OUT/'audit_verified_scores.csv')
SCORES=pd.read_csv(ROOT/'kaggle/13_robustness/output/seed_runs.csv')
MODELS={'ConvNeXtV2-T':'','Swin-T':'swin-','ResNet-50':'resnet-'}
def valid(p,n):
    assert p.shape==(n,6) and np.isfinite(p).all() and p.min()>=0 and np.allclose(p.sum(1),1,atol=1e-5)
def base(model,s):
    yhat=np.full(len(D),-1)
    for fold in range(5):
        path=(ROOT/f'kaggle/11_models/output/runs/{model}_f{fold}.npz' if s==0 else
              Path(__file__).parent/f'recovered-p1/runs/{model}_s{s}_f{fold}.npz')
        with np.load(path) as z:
            ix=z['te']; p=z['prob']
            assert np.array_equal(np.sort(ix),np.flatnonzero(D.fold_P1==fold))
            valid(p,len(ix))
            yhat[ix]=p.argmax(1)
    assert (yhat>=0).all()
    expected=SCORES[(SCORES.model==model)&(SCORES.seed==s)].macro_f1.item()
    assert abs(f1_score(Y,yhat,average='macro')-expected)<1e-10
    return yhat

def manifest(folder):
    m=pd.read_csv(folder/'review_manifest.csv')
    ix=['stem','label','cls','group_id']
    assert D[ix].equals(m[ix])
    return m

def nested(fine,coarse):
    assert pd.DataFrame(dict(a=fine,b=coarse)).groupby('a').b.nunique().max()==1

def boot_scores(pred,units,draws):
    cm=np.zeros((draws.shape[1],6,6))
    np.add.at(cm,(units,Y,pred),1)
    x=(draws@cm.reshape(len(cm),36)).reshape(-1,6,6)
    denom=x.sum(1)+x.sum(2)
    assert (denom>0).all()
    return (2*x.diagonal(axis1=1,axis2=2)/denom).mean(1)
def main():
    baseline={(m,s):base(m,s) for m in MODELS for s in range(3)}
    print('All nine grouped baseline scores and outer folds reproduced')
    u60=pd.factorize(manifest(OLD/'rld-review-group60-s0').review_group,sort=True)[0]
    assert len(np.unique(u60))==758
    nested(D.group_id,u60)
    rows=[]
    for model,protocol in [(m,'random') for m in MODELS]+[('ConvNeXtV2-T',k) for k in ['group2','crossclass']]:
        control=(model=='ConvNeXtV2-T' and protocol=='random')
        audit=AUD[(AUD.model==model)&(AUD.protocol==protocol)].set_index('seed')
        if not control and sorted(audit.index)!=[0,1,2]:continue
        preds=[];units=u60
        for s in range(3):
            folder=(OLD if control else OUT)/f'rld-review-{MODELS[model]}{protocol}-s{s}'
            m=manifest(folder)
            if protocol=='random':
                assert m.fold_review.equals(D.fold_P0)
            elif protocol=='group2':
                nested(m.review_group,u60)
            else:
                ids=pd.factorize(m.review_group,sort=True)[0]
                assert len(np.unique(ids))==2140
                nested(D.group_id,ids)
                if s:assert np.array_equal(ids,units)
                units=ids
            with np.load(folder/'pooled_predictions.npz') as z:
                assert np.array_equal(z['y'],Y)
                p=z['prob'];valid(p,len(Y))
                preds.append((p.argmax(1),baseline[model,s]))
        n=int(units.max())+1
        draws=np.random.default_rng(20261211).multinomial(n,np.full(n,1/n),size=2000).astype(float)
        deltas=[];scores=[];resamples=[]
        for s,(x,y) in enumerate(preds):
            a,b=[f1_score(Y,k,average='macro') for k in (x,y)]
            if not control:
                assert np.allclose([a,b,a-b],audit.loc[s,['macro_f1','p1','difference']].to_numpy(dtype=float),rtol=0,atol=1e-10)
            scores.append((a,b));deltas.append(a-b)
            resamples.append(boot_scores(x,units,draws)-boot_scores(y,units,draws))
        lo,hi=np.quantile(np.mean(resamples,axis=0),[.025,.975])
        alt,p1=np.mean(scores,axis=0)
        if control:
            assert np.allclose([alt-p1,lo,hi],[.150591,.126975,.178915],rtol=0,atol=1e-6)
        rows.append([model,protocol,3,alt,p1,alt-p1,lo,hi,n,*deltas])
    df=pd.DataFrame(rows,columns='model protocol seeds alternative_mean p1_mean alternative_minus_P1_mean ci_lo ci_hi bootstrap_units seed0 seed1 seed2'.split())
    df.to_csv(OUT/'paired_extensions.csv',index=False)
    print(df.to_string(index=False))
if __name__=='__main__':main()
