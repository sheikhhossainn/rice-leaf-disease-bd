# How capture frequency shapes the performance gap between random and grouped splits in rice disease classification

Sheikh Hossain Bin Bakhtiar ([@sheikhhossainn](https://github.com/sheikhhossainn)),
Sheikh Hasan Bin Bakhtiar, Humaira Habib Usha

GitHub contributors: [@sheikhhossainn](https://github.com/sheikhhossainn) ·
[@Humaira022](https://github.com/Humaira022) · [@mahihasan909-gif](https://github.com/mahihasan909-gif)

Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh

Manuscript (draft, target journal *Smart Agricultural Technology*): [`paper/main.pdf`](paper/main.pdf) · LaTeX source: [`paper/main.tex`](paper/main.tex)

## What changes when each capture group counts equally?

Of 9,769 photographs, 48.2% came from just 231 of the 2,198 inferred capture groups.
Under random splitting, 87.7% of test photographs had another photograph from the same group in the fitting set.
We compared random and grouped five-fold splits, then rescored the same predictions with equal total weight per group.

| Model | Random minus grouped macro-F1, per photograph | Same gap, equal group weights |
|---|---:|---:|
| ConvNeXtV2-Tiny | 0.151 | 0.063 |
| Swin-T | 0.149 | 0.063 |
| ResNet-50 | 0.093 | 0.030 |

Each entry averages three training seeds. The intervals in the [full results](output/review-revision/single-paper-2026-12-18/weighting_summary.csv) condition on the fitted models and partitions. Capture groups approximate photographic sequences. They do not identify individual plants or farms.

![Class balance by photograph and capture group](paper/figures/visual/class_balance.png)

## Reproduce the analysis

1. Clone the repository and install the analysis dependencies with `python -m pip install -r requirements.txt`.
2. Open the [validation guide](kaggle/16_review_validation/RUN.md) for the notebook workflow, or run the commands below from the repository root. The saved predictions suffice for rescoring on CPU.
3. Follow the [figure and LaTeX instructions](paper/FIGURE_EDITING.md) to rebuild the six figures and the manuscript.

```sh
python output/review-revision/verify_extensions.py
python output/review-revision/single-paper-2026-12-18/check_weighting.py
python output/review-revision/single-paper-2026-12-18/check_group_size.py
python output/review-revision/single-paper-2026-12-18/check_window_weighting.py
```

The [fold assignments](kaggle/01_audit_folds/output/folds.csv) and [per-run notebooks](kaggle/16_review_validation/jobs) document the experiments. The repository includes the unpacked replication files. Earlier [Kaggle notebooks](kaggle) retain their original analyses for provenance. Lesion and fusion experiments are outside this manuscript.

Retraining needs the [Kaggle working copy](https://www.kaggle.com/datasets/shahiismyname/riceleafdiseasebd-dataset), pretrained weights and access to the upstream Kaggle inputs specified in each kernel metadata file. The original photographs are by Munna et al., [RiceLeafDiseaseBD v3](https://doi.org/10.17632/86s4jzj2m4.3), CC BY 4.0. Figures include resized and augmented examples.

See [CITATION.cff](CITATION.cff) for citation details.

## License

| What | Licence |
|---|---|
| **Code**: notebooks and helper scripts | [MIT](LICENSE) |
| **Outputs, figures, splits and groups, notes, this README** | [CC BY 4.0](LICENSE-OUTPUTS.md) |

Credit the authors if you reuse the outputs. Figures that show dataset images stay attributed to the dataset's
authors, and any external-dataset images keep their original licences. Details are in
[`LICENSE-OUTPUTS.md`](LICENSE-OUTPUTS.md).
