from archive_directory import *
import json,pandas as pd,hashlib
root=base.parents[1]
audit=json.load(open(root/'paper/research/evidence/fresh_raw_annotation_audit.json'))
local={pathlib.Path(a['path']).name.lower():a['sha256'] for a in audit['files']}
def norm(s):return pathlib.Path(s).stem.lower().replace(' ','_')
images={}
for v in [1,2,3]:
 files=json.load(open(base/f'mendeley_v{v}.json'))
 c=max(files,key=lambda a:a['size'])['content_details']
 print(v,c['sha256_hash'])
 z=directory(v,c['size'])
 images[v]={norm(a.filename):(a.file_size,a.CRC) for a in z.infolist() if '/original images/' in a.filename.lower() and a.file_size}
 print('images',len(images[v]),'same name and CRC+size as V1',sum(images[1].get(k)==x for k,x in images[v].items()))
 f=base/f'v{v}_labels.json'
 if f.exists():
  rows=json.load(open(f))
  print('labels',len(rows),'exact matches',sum(local.get(pathlib.Path(k).name.lower())==x[0] for k,x in rows.items()),'total',sum(x[1] for x in rows.values()),'empty',[k for k,x in rows.items() if not x[1]][:1])
m=pd.read_excel(base/'v3_Dataset metadata.xlsx')
d=pd.read_csv(root/'kaggle/01_audit_folds/output/folds.csv')
a=m.assign(key=m.New_Filename.map(norm)).merge(d.assign(key=d.stem.map(norm)),on='key',validate='one_to_one')
print('metadata joined',len(a),'original filenames agree',(a.Original_Filename_x==a.Original_Filename_y).sum(),'class agree',(a.Class.str.lower()==a.cls.str.lower()).sum())
print('changed',a.loc[a.key.map(images[1])!=a.key.map(images[3]),'cls'].value_counts())
