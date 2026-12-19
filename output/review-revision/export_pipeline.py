from pathlib import Path
import numpy as np, pandas as pd, json
root=Path(__file__).resolve().parents[2]
src=root/'paper/figures/visual/source'
df=pd.read_csv(src/'folds.csv')
ix=df.index[df.stem=='brown_spot_1518'].item()
assert df.loc[ix,'fold_P0']==df.loc[ix,'fold_P1']==0
runs=root/'kaggle/11_models/output/runs'
frames=[]
for m in ['ConvNeXtV2-T','Swin-T','ResNet-50']:
    h=pd.read_csv(runs/f'{m}_f0_hist.csv')
    assert len(h)==12 and abs(h.val_f1.max()-json.loads((runs/f'{m}_f0_info.json').read_text())['best_val_f1'])<1e-6
    frames.append(h)
pd.concat(frames).to_csv(src/'pipeline_trace.csv',index=False)
d=df.groupby('label').cls.first().to_frame()
for name,key in [('random','P0'),('group10','P1')]:
    f=root/f'output/kaggle-review-runs/rld-review-{name}-s0'
    assert pd.read_csv(f/'review_manifest.csv').stem.equals(df.stem)
    a=np.load(f/'pooled_predictions.npz')['prob'][ix]
    assert np.isclose(a.sum(),1)
    d[key]=a
z=np.load(runs/'ConvNeXtV2-T_f0.npz')
np.testing.assert_allclose(d.P1,z['prob'][z['te']==ix][0],atol=1e-6)
print(d)
d.to_csv(src/'pipeline_test.csv')
