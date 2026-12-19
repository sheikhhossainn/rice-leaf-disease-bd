from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2]
src=root/'paper/figures/visual/source'
d=pd.read_csv(src/'folds.csv')
g=d[d.group_id==488].sort_values('dt')
assert len(g)==6 and set(g.label)=={2}
out=g[['stem','dt','group_id']].copy()
for k,name in enumerate(['random','group10']):
 for seed in range(3):
    p=root/f'output/kaggle-review-runs/rld-review-{name}-s{seed}'
    m=pd.read_csv(p/'review_manifest.csv')
    assert m.stem.equals(d.stem)
    z=np.load(p/'pooled_predictions.npz')
    assert np.array_equal(z['y'],d.label)
    out[f'p{k}_s{seed}']=z['prob'][g.index,2]
    if seed:continue
    for fold in range(5):
        roles=np.load(p/f'runs/roles_f{fold}.npz')
        r=[next(key for key in ['train','validation','test'] if i in roles[key]) for i in g.index]
        assert np.array_equal(np.array(r)=='test',g[f'fold_P{k}']==fold)
        out[f'p{k}_f{fold}']=r
print(out.T)
out.to_csv(src/'method_example.csv',index=False)
