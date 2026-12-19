import io,zipfile,pathlib
base=pathlib.Path(__file__).resolve().parent
class Tail(io.BytesIO):
 def __init__(self,file,size):
  x=file.read_bytes()
  self.start=size-len(x)
  super().__init__(x)
 def tell(self):return super().tell()+self.start
 def seek(self,off,whence=0):
  if not whence:off-=self.start
  return super().seek(off,whence)+self.start
def directory(v,size):
 return zipfile.ZipFile(Tail(base/f'v{v}_tail.bin',size))
if __name__=='__main__':
 z=directory(3,5632829086)
 print(len(z.filelist))
 for a in z.filelist[::4000]:print(a.filename,a.header_offset)
 import pandas as pd
 print(pd.read_excel(base/'v3_Dataset metadata.xlsx').head(1).to_string())
