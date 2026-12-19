"""Optional replay of notebook 10/11 preprocessing for Figure 3. Requires CPU PyTorch."""
import io
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

def augment(x, out_size, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3), max_rot=20, jitter=0.2):
    """Kernel 10's augmentation. x: float (B, 3, H, W) in [0, 1] -> (B, 3, out_size, out_size)."""
    B, d = x.shape[0], x.device
    U = lambda lo, hi: torch.empty(B, device=d).uniform_(lo, hi)
    area, logr = U(*scale), U(np.log(ratio[0]), np.log(ratio[1]))
    w = torch.sqrt(area * torch.exp(logr)).clamp(max=1); h = torch.sqrt(area / torch.exp(logr)).clamp(max=1)
    cx, cy = U(-1, 1) * (1 - w), U(-1, 1) * (1 - h)
    a = U(-max_rot, max_rot) * np.pi / 180
    fx = torch.where(torch.rand(B, device=d) < 0.5, -1.0, 1.0); fy = torch.where(torch.rand(B, device=d) < 0.5, -1.0, 1.0)
    theta = torch.stack([torch.stack([w * fx * torch.cos(a), -h * fy * torch.sin(a), cx], 1),
                         torch.stack([w * fx * torch.sin(a), h * fy * torch.cos(a), cy], 1)], 1)
    y = F.grid_sample(x, F.affine_grid(theta, (B, 3, out_size, out_size), align_corners=False),
                      mode="bilinear", padding_mode="reflection", align_corners=False)
    y = y * U(1 - jitter, 1 + jitter)[:, None, None, None]
    m = y.mean((1, 2, 3), keepdim=True); y = (y - m) * U(1 - jitter, 1 + jitter)[:, None, None, None] + m
    g = y.mean(1, keepdim=True); y = (y - g) * U(1 - jitter, 1 + jitter)[:, None, None, None] + g
    return y.clamp(0, 1)


def replay():
    root=Path(__file__).resolve().parents[1]/'figures/visual/source/originals'
    torch.manual_seed(42)
    for suffix in (1513,1518):
        im=ImageOps.exif_transpose(Image.open(root/f'brown_spot_{suffix}.jpg')).convert('RGB')
        assert im.size==(1024,1024)
        jpeg=io.BytesIO()
        im.resize((384,384),Image.Resampling.BICUBIC).save(jpeg,format='JPEG',quality=95)
        loaded=Image.open(jpeg).resize((256,256),Image.Resampling.BICUBIC)
        x=torch.from_numpy(np.array(loaded)).permute(2,0,1)[None].float()/255
        if suffix==1513:
            loaded.save(root/'loaded_1513.png')
            batch=augment(x.repeat(3,1,1,1),224)
        else:
            batch=F.interpolate(x,size=(224,224),mode='bilinear',antialias=True,align_corners=False)
        for i,y in enumerate(batch):
            Image.fromarray((255*y.permute(1,2,0)).round().byte().numpy()).save(root/f'input_{suffix}_{i}.png')
if __name__=='__main__': replay()
