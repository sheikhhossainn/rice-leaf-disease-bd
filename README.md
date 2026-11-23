# Rice Leaf Disease (RLD) — experiments and paper

Kaggle notebooks, outputs and manuscript source for the RiceLeafDiseaseBD study.

## Layout
- `kaggle/01_*` … `kaggle/15_*` — one folder per Kaggle kernel (`shahiismyname/rld-NN-*`).
  Each has the `.ipynb` pushed to Kaggle, the `.py` source it was generated from
  (`kaggle/tools/py2nb.py`), `kernel-metadata.json`, and `output/` pulled back from Kaggle.
- `kaggle/09_xai/xai_followup.*` — local-only CPU follow-up on the 09 outputs (not a Kaggle kernel).
- `kaggle/analysis/` — local analysis and paper figure/data scripts.
- `kaggle/src/` — worker scripts used by kernels 05 and 06.
- `paper/` — LaTeX source (`main.tex`, `refs.bib`) and figures.
- `Research_Plan.md`, `Related_Work_Matrix.md` — planning notes.

Dataset: `shahiismyname/riceleafdiseasebd-dataset` (v2).
