from archive_directory import *
import requests,json,hashlib,concurrent.futures,struct,zlib
def inventory(v):
 f=base/f'mendeley_v{v}.json'
 if not f.exists():
  r=requests.get(f'https://data.mendeley.com/public-api/datasets/86s4jzj2m4/files?folder_id=root&version={v}',headers={'Accept':'application/vnd.mendeley-public-dataset.1+json'},timeout=30)
  assert isinstance(r.json(),list)
  f.write_bytes(r.content)
 files=json.loads(f.read_bytes())
 print(v,[(a['filename'],a['size']) for a in files])
 c=max(files,key=lambda a:a['size'])['content_details']
 def part(a,b):
  with requests.get(c['download_url'],headers={'Range':f'bytes={a}-{b}'},stream=True,timeout=45) as r:
   assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {a}-{b}/'),(r.status_code,r.headers.get('Content-Range'))
   return r.content
 f=base/f'v{v}_tail.bin'
 if not f.exists():f.write_bytes(part(c['size']-8000000,c['size']-1))
 z=directory(v,c['size'])
 txt=[a for a in z.infolist() if a.filename.lower().endswith('.txt')]
 print(v,len(txt),sum(a.file_size==0 for a in txt))
 chunks=[]
 for a in sorted(txt,key=lambda a:a.header_offset):
  if not chunks or a.header_offset-chunks[-1][-1].header_offset>5000:chunks.append([])
  chunks[-1].append(a)
 print(v,len(chunks))
 assert len(chunks)<15
 rows={}
 for i,chunk in enumerate(chunks):
  start=chunk[0].header_offset
  end=chunk[-1].header_offset+chunk[-1].compress_size+512
  assert end-start<4000000
  f=base/f'v{v}_txt_{i}.bin'
  if not f.exists():f.write_bytes(part(start,end))
  buf=f.read_bytes()
  for a in chunk:
   pos=a.header_offset-start
   assert buf[pos:pos+4]==b'PK\x03\x04'
   pos+=30+sum(struct.unpack_from('<HH',buf,pos+26))
   raw=buf[pos:pos+a.compress_size]
   if a.compress_type==8:raw=zlib.decompress(raw,-15)
   assert zlib.crc32(raw)==a.CRC and len(raw)==a.file_size
   rows[a.filename]=[hashlib.sha256(raw).hexdigest(),sum(bool(x.strip()) for x in raw.splitlines())]
 print(v,'total',sum(x[1] for x in rows.values()))
 (base/f'v{v}_labels.json').write_text(json.dumps(rows))
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(3) as pool:
  for f in concurrent.futures.as_completed([pool.submit(inventory,v) for v in [1,2,3]]):
   if f.exception():print(repr(f.exception()))
