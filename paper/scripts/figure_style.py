"""Shared scientific figure style. SVG labels remain editable text."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, VERM, SKY, PURPLE, GREY = (
    '#185784','#C47A32','#267D78','#B64926','#629ABA','#805589','#637786')
MODEL_COLORS = dict(zip(['ConvNeXtV2-T','Swin-T','DINOv2 ViT-S','ResNet-50',
                        'EfficientNetV2-S','EfficientNet-B0','MobileNetV3-L'],
                       [BLUE,ORANGE,VERM,GREEN,SKY,PURPLE,GREY]))
def configure():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
        'axes.titleweight':'bold','axes.titlesize':9.5,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'legend.fontsize':8,'legend.frameon':False,'axes.linewidth':.65,
        'lines.linewidth':1.2,'axes.edgecolor':'#555555','axes.labelcolor':'#192F40',
        'text.color':'#192F40','xtick.color':'#444444','ytick.color':'#444444',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False,
        'savefig.facecolor':'white','figure.facecolor':'white'})
def save_figure(fig, out, name):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for ax in fig.axes:
        for collection in ax.collections: collection.set_rasterized(False)
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',pad_inches=.08,
                    **({'dpi':220} if ext=='png' else {}))
    plt.close(fig)
def grid(ax, axis='y'):
    ax.grid(axis=axis,color='#dae2e7',linewidth=.5);ax.set_axisbelow(True)
