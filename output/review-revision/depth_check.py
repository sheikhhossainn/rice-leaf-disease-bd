import re,timm,torch
from pathlib import Path
print(timm.__version__)
for k in re.findall(r'& \\texttt\{([^}]+)\}',Path('paper/main.tex').read_text(encoding='utf8')):
 k=k.replace('\\_', '_')
 if '.' not in k or not timm.is_model(k): continue
 with torch.device("meta"): m=timm.create_model(k,pretrained=False,num_classes=6,**({"img_size":224} if k.startswith("vit") else {}))
 if k.startswith('resnet'): st=[getattr(m,f'layer{i}') for i in range(1,5)]
 elif k.startswith('convnext'): st=[s.blocks for s in m.stages]
 elif k.startswith('swin'): st=[s.blocks for s in m.layers]
 elif k.startswith('vit'): st=[m.blocks]
 else: st=m.blocks[:-1] if k.startswith("mobilenet") else m.blocks
 print(k,[len(s) for s in st],[type(s[0]).__name__ for s in st],sum(p.numel() for p in m.parameters()))

