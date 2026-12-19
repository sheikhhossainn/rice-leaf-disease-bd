from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parents[2]
src=root/'paper/figures/visual/source'
d=pd.read_csv(src/'folds.csv')
gallery=pd.read_csv(src/'originals/gallery.csv')
assert list(d.sort_values('stem').groupby('label').sample(1,random_state=20261216).stem)==list(gallery.stem)
i=d.set_index('stem').index.get_indexer(gallery.stem)
assert np.array_equal(d.label.values[i],np.arange(6))
scores=[]
for model in pd.read_csv(root/'paper/figures/data/benchmark.csv').model:
    probs=np.empty((len(d),6))
    for fold in range(5):
        z=np.load(root/'kaggle/11_models/output/runs'/f"{model.replace(' ','_')}_f{fold}.npz")
        assert np.array_equal(np.sort(z['te']),np.where(d.fold_P1==fold)[0])
        probs[z['te']]=z['prob']
    scores.extend([[model,d.stem[k],*probs[k]] for k in i])
    print(model,probs[i].argmax(1),probs[i].max(1).round(2))
for name in ['random','group10']:
    folder=root/f'output/kaggle-review-runs/rld-review-{name}-s0'
    assert pd.read_csv(folder/'review_manifest.csv').stem.equals(d.stem)
    k=d.index[d.stem=='brown_spot_1518'].item()
    z=np.load(folder/'pooled_predictions.npz')
    assert np.array_equal(z['y'],d.label)
    scores.append([name,d.stem[k],*z['prob'][k]])
a=pd.DataFrame(scores,columns=['model','stem',*gallery.cls])
assert np.allclose(a.iloc[:,2:].sum(axis=1),1,atol=1e-5)
a.to_csv(src/'illustrated_predictions.csv',index=False)
