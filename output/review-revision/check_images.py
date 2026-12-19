from archive_directory import *
import pandas as pd
z=directory(3,5632829086)
def norm(s):return pathlib.Path(s).stem.lower().replace(' ','_')
ref={norm(a.filename):(a.file_size,a.CRC,pathlib.Path(a.filename).parent.name.lower().replace(' ','_')) for a in z.infolist() if '/original images/' in a.filename.lower() and a.file_size}
d=pd.read_csv(base/'crc/image_checks.csv')
assert len(ref)==len(d)==d.name.map(norm).nunique()==9769
assert set(ref)==set(d.name.map(norm))
bad=[r.name for r in d.itertuples() if ref[norm(r.name)]!=(r.size,r.crc,r.folder.lower().replace(' ','_'))]
print('Kaggle vs V3 original files',len(d),'mismatches',len(bad),bad[:10])
print('distinct SHA256',d.sha256.nunique())
