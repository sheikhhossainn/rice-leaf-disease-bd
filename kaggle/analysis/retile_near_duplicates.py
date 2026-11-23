"""Re-tile kaggle/01_audit_folds/output/fig_near_duplicate_examples.png (6 pairs stacked in one column, labels too
small for print) into a 2 x 3 grid of pairs at full text width. Writes paper/figures/img/fig_near_duplicate_examples.pdf.
Pairs are the first two images of the six largest groups; five are Brown Spot and one is Rice Tungro."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

SRC = "kaggle/01_audit_folds/output/fig_near_duplicate_examples.png"
DST = "paper/figures/img/fig_near_duplicate_examples.pdf"
LABELS = ["Brown Spot"] * 5 + ["Rice Tungro"]
im = np.asarray(Image.open(SRC).convert("RGB"))
# row bands (image area only) and the two columns, found from the non-white profile of the source figure
bands = [(90, 592), (683, 1185), (1276, 1779), (1869, 2372), (2463, 2965), (3056, 3559)]
cols = [(65, 568), (631, 1134)]
tiles = [[im[y0:y1 + 1, x0:x1 + 1] for (x0, x1) in cols] for (y0, y1) in bands]

fig = plt.figure(figsize=(7.2, 3.0))
gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 0.18, 1, 1, 0.18, 1], wspace=0.04, hspace=0.28)
# 2 rows x 3 pairs -> use 2 + 2 + 2 columns per row with spacer columns
fig.clf()
gs = fig.add_gridspec(2, 8, width_ratios=[1, 1, 0.12, 1, 1, 0.12, 1, 1], wspace=0.03, hspace=0.30)
for k, (pair, lab) in enumerate(zip(tiles, LABELS)):
    r, c = divmod(k, 3)
    c0 = c * 3
    for j in range(2):
        ax = fig.add_subplot(gs[r, c0 + j]); ax.imshow(pair[j]); ax.axis("off")
        if j == 0:
            ax.set_title(f"{chr(97 + k)}) {lab}", fontsize=8, loc="left")
fig.savefig(DST, bbox_inches="tight", dpi=200)
print("wrote", DST)
