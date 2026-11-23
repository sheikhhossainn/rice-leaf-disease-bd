# How well do field rice leaf disease classifiers generalise?

**A leakage-aware, statistically controlled benchmark on RiceLeafDiseaseBD**

Sheikh Hossain Bin Bakhtiar ([@sheikhhossainn](https://github.com/sheikhhossainn)),
Sheikh Hasan Bin Bakhtiar, Humaira Habib Usha

GitHub contributors: [@sheikhhossainn](https://github.com/sheikhhossainn) ·
[@Humaira022](https://github.com/Humaira022) · [@mahihasan909-gif](https://github.com/mahihasan909-gif)

Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh

Manuscript (draft, target journal *Smart Agricultural Technology*): [`paper/main.pdf`](paper/main.pdf) · LaTeX source: [`paper/main.tex`](paper/main.tex)

> **Status:** draft manuscript, not yet peer reviewed. All numbers below come from the notebooks in this repository.

**Start here**

- **Just want the findings?** Read [The short version](#the-short-version) and [Results](#results).
- **Want the full argument?** Read the [paper](paper/main.pdf).
- **Want to reuse the splits?** Use [`folds.csv`](kaggle/01_audit_folds/output/folds.csv); see [Key terms](#key-terms).
- **Want to rerun things?** Go to [Reproducing the work](#reproducing-the-work).

---

## The short version

Published rice leaf disease classifiers often report 90-99% accuracy. Most do not say how near-identical
photos were handled when the data was split into train and test. This repository holds everything behind a
study that **measures how much that matters**, on a Bangladeshi field dataset of 9,769 smartphone images.

The dataset has a catch: photos were taken in **bursts**, many shots of the same leaf within seconds. A normal
random split puts burst-mates on both sides, so the test set rewards memorisation. We found:

| Question | Answer |
|---|---|
| How much does a random split inflate scores? | Macro-F1 **0.897 (random) vs 0.751 (burst-grouped)**, a gap of +0.146. A difference-in-differences control says leaked copies, not easier images, cause most of it. |
| How many test images have a burst-mate in training under a random split? | **88.6%** |
| Which model is best? | **ConvNeXtV2-T and Swin-T are tied** over three seeds (0.745 vs 0.743). Both beat ResNet-50 by about 0.025 in every seed. |
| What happens on a new date? | Macro-F1 drops by **0.05 to 0.11** |
| What happens with a new phone? | Drops by **0.17 to 0.47**, depending on model and seed. A control shows this is a capture-source effect, not just less training data. |
| What about other people's rice datasets? | Macro-F1 **0.30 to 0.59** (chance level 0.25 to 0.50) |
| Do lesion boxes help? | Expert-box crops add **+0.016** macro-F1 (about what a model ensemble adds). Our small detector's crops add nothing. Box-guided training moves attention onto lesions but does not improve accuracy or robustness. |

The study proposes no new architecture. Its contribution is careful measurement, a data audit, and a
released set of groups, folds and code.

---

## Contents

- [Key terms](#key-terms)
- [Dataset](#dataset)
- [What we did](#what-we-did)
- [Results](#results)
- [Repository map: the 15 notebooks](#repository-map-the-15-notebooks)
- [Reproducing the work](#reproducing-the-work)
- [Limitations](#limitations)
- [How to cite](#how-to-cite)
- [License](#license)
- [Data and credits](#data-and-credits)

---

## Key terms

| Term | Meaning here |
|---|---|
| **Burst** | A run of same-class photos taken seconds apart, usually of the same leaf |
| **Group** | A set of images linked by near-identical pixels or a capture gap of at most 10 s. Groups are never split between train and test in P1 |
| **Leak rate** | Share of test images that have a same-group image in the training set |
| **Macro-F1** | F1 averaged over the six classes with equal weight, so small classes count as much as large ones |
| **Grouped split (P1)** | Cross-validation that keeps whole groups together. This is the main protocol |
| **Group bootstrap** | Confidence intervals made by resampling groups, not single images, because burst images are not independent |
| **Holm correction** | Adjusts p-values when many comparisons are made at once |
| **Difference-in-differences** | Compares a gap under two conditions, here to separate leakage from "burst images are just easier" |
| **Pointing game** | Share of images where the most-attended Grad-CAM pixel lands inside a lesion box |

**Columns of [`folds.csv`](kaggle/01_audit_folds/output/folds.csv)** (one row per image): `cls`, `label`, `stem`,
`Original_Filename`, `Original_Width_px`, `Original_Height_px`, `dt` (capture time), `date`, `device` (capture
source inferred from file name), `orient`, `phash` (64-bit perceptual hash), `group_id` (burst group),
`fold_P0` and `fold_P1` (fold 0 to 4), `P2_split` and `P3_split` (train or test).

---

## Dataset

**RiceLeafDiseaseBD v2** ([Mendeley Data, CC BY 4.0](https://doi.org/10.17632/86s4jzj2m4.2)): smartphone
photos from rice fields in Bangladesh, 2025.

- 9,769 RGB images, resized by the dataset authors to 1024 x 1024 px.
- Six classes: Healthy (1,575), Blast (1,326), Brown Spot (2,178), Leaf Smut (724), Rice Tungro (2,244),
  Sheath Blight (1,722).
- 70,067 YOLO-format lesion boxes on 8,194 diseased images.
- A metadata sheet gives each image's original file name, from which we parse the capture time and the
  naming convention. The two conventions (`IMG_*` and `YYYYMMDD_HHMMSS`) are taken to be two phones and used
  as a "device" label. This is inferred from file names, not camera metadata.

Four external datasets are used only for testing: Dhan-Shomadhan (field and white-background photos
separately), the UCI rice leaf set, and the Rice Diseases Image Dataset (RDID, Kaggle).

Our Kaggle kernels read the dataset from `shahiismyname/riceleafdiseasebd-dataset` (v2). Notebooks 14 and 15 also
read the external sets from Kaggle: `aksharpujara/dhan-shomadhan-rice-leaf-diseases-dataset`,
`vbookshelf/rice-leaf-diseases` (the UCI rice leaf images) and `minhhuy2810/rice-diseases-image-dataset` (RDID).

---

## What we did

### 1. Audited the data (notebooks [01](kaggle/01_audit_folds/audit_folds.ipynb), [07](kaggle/07_eda/eda.ipynb), [10](kaggle/10_preprocessing/preprocessing.ipynb))

- **Burst groups.** Two same-class images are linked if their 64-bit perceptual hashes differ in at most
  8 bits, **or** they are consecutive shots less than or equal to 10 s apart. Connected components give
  **2,198 groups** (mean size 4.4, largest 101). Only 950 images are singletons, and 48% of images sit in
  groups larger than ten.
- **Leak rate.** Under a random split, 88.6% of test images have a same-group image in training. The rate is
  74% with a 2 s gap and 97% with a 60 s gap, so it depends strongly on the grouping rule.
- **Confounds.** Class is associated with capture date (Cramer's V 0.36), device (0.31) and orientation (0.33).
  For example, 1,485 of 1,722 Sheath Blight images come from phone B and only 237 from phone A. A random
  forest that never sees a leaf, only capture metadata, reaches macro-F1 0.60 under a random split (chance 0.18).
- **Label conflicts.** 139 near-duplicate pairs (184 images, 1.9%) are filed under *different* classes.
- **Box class IDs are wrong in v2.** Rice Tungro boxes carry the Leaf Smut ID and Sheath Blight boxes carry
  the Tungro ID. We reassign every box the class of its image folder.
- **Lesions are tiny.** The median box is 15 to 27 px wide in a 1024 px image, and 69% of boxes fall below 8 px
  at the usual 224 px input.

![Distribution of burst-group sizes (log-log)](kaggle/01_audit_folds/output/fig_group_sizes.png)

*Group sizes: 950 singletons, but a long tail of bursts up to 101 images.*

### 2. Defined five evaluation protocols

| Protocol | What is held apart | Purpose |
|---|---|---|
| **P0 random** | nothing (stratified 5-fold on images) | measure inflation only |
| **P1 burst-grouped** (main) | whole burst groups | honest in-distribution score |
| **P2 temporal** | last capture date (3 May 2025, 1,964 images) | new-day shift |
| **P3 device** | all phone-B images (4,656); train on phone A | new-camera shift |
| **P4 external** | other datasets entirely | new-project shift |

All assignments use seed 42 and are frozen in
[`kaggle/01_audit_folds/output/folds.csv`](kaggle/01_audit_folds/output/folds.csv). Ten percent of training
groups form an inner validation set for checkpoint selection. The test set is never used for any choice.

### 3. Trained seven backbones with one shared recipe

ConvNeXtV2-Tiny, Swin-T, ResNet-50, EfficientNetV2-S, DINOv2 ViT-S/14, EfficientNet-B0, MobileNetV3-Large
(all ImageNet-pretrained, from `timm`). Same recipe everywhere: AdamW (lr 1e-4, weight decay 0.05), one-cycle
schedule, 12 epochs, batch 32, mixed precision, label smoothing 0.1, drop-path 0.1, random-resized-crop to
224 px with flips, rotation and colour jitter. About 60 GPU-hours on Kaggle Tesla T4s.

### 4. Used statistics that respect the burst structure

- **Group bootstrap** (2,000 resamples of the 2,198 groups, not of single images) for every confidence interval.
- **Paired comparisons** on identical images, with **Holm correction** within each family of tests.
- **Seed-consistency rule.** Two models count as *different* only if the corrected p < 0.05 **and** the
  difference has the same sign for every training seed. Otherwise they are called *not different*.
- **Difference-in-differences** for leakage (using the grouped split as a placebo) and for shift (with a
  size-matched control that splits the device drop into "less data" and "new phone").
- **Variance decomposition** of run-level macro-F1 into model, fold and seed.

### 5. Ran the analyses

Leakage, backbone benchmark, three-seed robustness, ablation (augmentation, resolution), label noise
(re-scoring, retraining, confident learning), temporal/device/external shift, lesion-level information
(oracle crops, detector crops, box-guided training) and explainability (Grad-CAM).

---

## Results

Primary metric is **macro-F1** (unweighted mean over the six classes), pooled over the 9,769 out-of-fold
predictions, with 95% group-bootstrap intervals.

### Leakage

ConvNeXtV2-T, trained identically under both protocols:

| Protocol | Macro-F1 [95% CI] | Accuracy |
|---|---|---|
| P0 random | 0.897 [0.885, 0.907] | 0.908 |
| P1 grouped | 0.751 [0.730, 0.771] | 0.777 |
| Inflation | **+0.146** [+0.124, +0.168] | +0.131 |

Burst images could just be easier. The placebo test checks this. Under P0, images in multi-image groups are
0.198 more accurate than singletons. Under P1, where no burst-mate is ever in training, the same gap is only
0.058. The difference, **0.140 (0.108 to 0.171)**, is the leakage effect and is about as large as the whole
accuracy rise.

![Leakage placebo test](kaggle/12_ablation/output/figs/ablation_leakage_placebo.png)

### Backbone benchmark (P1, grouped 5-fold)

| Model | Params | Macro-F1 [95% CI] | Throughput (img/s, T4) | vs ConvNeXtV2-T (Holm p) |
|---|---|---|---|---|
| ConvNeXtV2-T | 27.9 M | **0.751** [0.730, 0.771] | 357 | n/a |
| Swin-T | 27.5 M | 0.744 [0.723, 0.764] | 430 | tied (0.28) |
| DINOv2 ViT-S/14 | 21.6 M | 0.729 [0.709, 0.749] | 725 | worse (0.012) |
| ResNet-50 | 23.5 M | 0.728 [0.707, 0.749] | 777 | worse (0.012) |
| EfficientNetV2-S | 20.2 M | 0.705 [0.683, 0.725] | 563 | worse (0.003) |
| EfficientNet-B0 | 4.0 M | 0.650 [0.629, 0.671] | 1,339 | worse (0.003) |
| MobileNetV3-L | 4.2 M | 0.649 [0.626, 0.669] | 2,457 | worse (0.003) |

![Backbone comparison](kaggle/11_models/output/figs/models_comparison.png)

- **No single winner.** With three seeds, ConvNeXtV2-T and Swin-T differ by +0.002 (-0.008 to +0.012) and the
  sign flips between seeds. A single run cannot rank them. Both beat ResNet-50 by about 0.025 with the same sign
  in all three seeds.
- **Speed trade-off.** ResNet-50 and DINOv2 ViT-S run about twice as fast as the leaders for about two points of
  macro-F1. The 4 M-parameter mobile nets are 4 to 7 times faster for about ten points.
- **Hard classes.** Healthy, Tungro and Sheath Blight are recognised well (F1 0.84 to 0.91). Blast, Brown Spot
  and especially Leaf Smut (F1 0.526) are confused with each other.
- **What does not matter much.** Removing augmentation costs 0.018. Input size (128, 224, 320, 384 px) has no
  significant effect. The 184 conflicting-label images change every model's score by only about 0.006 and
  leave the ranking untouched.

### Distribution shift

![Temporal and device shift](kaggle/14_domain_shift/output/figs/shift_paired.png)

| Shift | Macro-F1 change | Notes |
|---|---|---|
| New date (P2) | **-0.05 to -0.11** | single runs; the test date is half Sheath Blight, so class mix may contribute |
| New phone (P3) | **-0.17 to -0.47** | ConvNeXtV2-T alone ranges -0.173 to -0.347 across three seeds |
| External sets (P4) | **0.30 to 0.59** absolute | 0.25 to 0.49 below the same model in-domain |

The device drop for ConvNeXtV2-T splits into **-0.031** from having less training data and **-0.316** from the
new phone. Three seeds of the *same* model differ by up to 0.17 in device-shift cost, about eleven times the
in-domain seed spread, so single-run shift results are provisional.

### Lesion information and explainability

- **Oracle crops** (cut around expert boxes) fused with the global model: 0.751 to 0.767 (+0.016, p < 0.001).
  A five-backbone ensemble with no crops gains +0.013, so crops may add little beyond what any second model adds.
- **Our detector does not recover the gain.** YOLO11n reaches mAP@0.5 of about 0.18 and finds no lesion in 56%
  of test images. Fused macro-F1 is 0.746 vs 0.747 for the global model alone.
- **Box-guided training** (classification loss plus a heatmap loss against box masks) raises the Grad-CAM
  pointing-game score from 0.363 to 0.400, but macro-F1 changes by -0.007 and the effect on device shift is
  inconclusive across seeds.
- **Grad-CAM** (notebook [09](kaggle/09_xai/xai.ipynb)): attention energy inside lesion boxes is 0.170 against 0.070 expected by chance for
  ConvNeXtV2-T. Blanking the five most-attended cells lowers the predicted-class probability by 0.35, versus 0.03
  for five random cells. On wrong predictions, ConvNeXtV2-T and EfficientNet-B0 put more attention on the image
  border (+0.07 and +0.06); Swin-T does not.

![Box-guided attention examples](paper/figures/img/box_attention_examples.jpg)

*One test image per class. Row 1: box mask. Rows 2 to 3: Grad-CAM of the control and the box-guided model.
Row 4: the auxiliary lesion heatmap. Some v2 boxes sit on background vegetation, so the supervision may be noisy.*

### A minimal checklist for field plant-disease benchmarks

1. Group burst images before splitting, report the leak rate, and test how it changes with the grouping rule.
2. Run metadata-only and image-statistics baselines to expose shortcuts.
3. Use a group bootstrap, paired comparisons and multiplicity correction.
4. Train at least three seeds before claiming one model beats another.
5. Test temporal, device and external shift.
6. Treat single-run shift results as provisional.

---

## Repository map: the 15 notebooks

Each folder under `kaggle/` is one Kaggle kernel (`shahiismyname/rld-NN-...`). It holds the `.ipynb` that ran on
Kaggle, the `.py` source it was generated from, `kernel-metadata.json` (which lists the dataset and upstream
kernels it consumes), and an `output/` folder pulled back from Kaggle.

| # | Notebook | What it does |
|---|---|---|
| 01 | [`audit_folds.ipynb`](kaggle/01_audit_folds/audit_folds.ipynb) · [`.py`](kaggle/01_audit_folds/audit_folds.py) · [outputs](kaggle/01_audit_folds/output) | Perceptual-hash and capture-time **burst groups**, frozen P0/P1/P2/P3 splits (`folds.csv`), cross-class duplicate pairs, audit figures |
| 02 | [`baseline.ipynb`](kaggle/02_baseline_convnext/baseline.ipynb) · [`.py`](kaggle/02_baseline_convnext/baseline.py) · [outputs](kaggle/02_baseline_convnext/output) | Early single-fold pilot. **Superseded** by 11 to 14 |
| 03 | [`cv_resolution.ipynb`](kaggle/03_cv_resolution/cv_resolution.ipynb) · [`.py`](kaggle/03_cv_resolution/cv_resolution.py) · [outputs](kaggle/03_cv_resolution/output) | ConvNeXtV2-T grouped 5-fold at 224 and 384 px (512 px on fold 0), reading 1024 px originals |
| 04 | [`lesion_bench.ipynb`](kaggle/04_lesion_bench/lesion_bench.ipynb) · [outputs](kaggle/04_lesion_bench/output) | Earlier pipeline: **oracle lesion-crop** model and first backbone benchmark |
| 05 | [`detector_pipeline.ipynb`](kaggle/05_detector_pipeline/detector_pipeline.ipynb) · [outputs](kaggle/05_detector_pipeline/output) | Earlier pipeline: **YOLO11n detector** then crop classifier (the realistic version of 04) |
| 06 | [`box_supervised.ipynb`](kaggle/06_box_supervised/box_supervised.ipynb) · [outputs](kaggle/06_box_supervised/output) | Earlier pipeline: box-supervised heatmap model, heatmap-guided crops, low-confidence detector rescue |
| 07 | [`eda.ipynb`](kaggle/07_eda/eda.ipynb) · [`.py`](kaggle/07_eda/eda.py) · [outputs](kaggle/07_eda/output) | Exploratory analysis: inventory, class balance, duplicates, confounds, shortcut baselines |
| 08 | [`stats.ipynb`](kaggle/08_stats/stats.ipynb) · [`.py`](kaggle/08_stats/stats.py) · [outputs](kaggle/08_stats/output) | Final **statistical comparison** of the seven models: group bootstrap, Holm, calibration, error analysis, fusion |
| 09 | [`xai.ipynb`](kaggle/09_xai/xai.ipynb) · [`.py`](kaggle/09_xai/xai.py) · [outputs](kaggle/09_xai/output) | **Grad-CAM** alignment, faithfulness (deletion) and the leakage test. [`xai_followup.ipynb`](kaggle/09_xai/xai_followup.ipynb) is a local-only CPU follow-up (placebo, border use, Holm) |
| 10 | [`preprocessing.ipynb`](kaggle/10_preprocessing/preprocessing.ipynb) · [`.py`](kaggle/10_preprocessing/preprocessing.py) · [outputs](kaggle/10_preprocessing/output) | Box class-ID fix, one-time resize cache, final grouped folds, normalisation statistics |
| 11 | [`models.ipynb`](kaggle/11_models/models.ipynb) · [`.py`](kaggle/11_models/models.py) · [outputs](kaggle/11_models/output) | **Seven-backbone benchmark** on P1, one shared recipe |
| 12 | [`ablation.ipynb`](kaggle/12_ablation/ablation.ipynb) · [`.py`](kaggle/12_ablation/ablation.py) · [outputs](kaggle/12_ablation/output) | One-factor-at-a-time ablation: random split, no augmentation, 128 px, 320 px |
| 13 | [`robustness.ipynb`](kaggle/13_robustness/robustness.ipynb) · [`.py`](kaggle/13_robustness/robustness.py) · [outputs](kaggle/13_robustness/output) | **Label noise** (re-score, retrain, confident learning) and **three-seed** robustness |
| 14 | [`domain_shift.ipynb`](kaggle/14_domain_shift/domain_shift.ipynb) · [`.py`](kaggle/14_domain_shift/domain_shift.py) · [outputs](kaggle/14_domain_shift/output) | **Temporal, device and external-dataset** shift with paired and size-matched controls |
| 15 | [`box_guided.ipynb`](kaggle/15_box_guided/box_guided.ipynb) · [`.py`](kaggle/15_box_guided/box_guided.py) · [outputs](kaggle/15_box_guided/output) | **Box-guided training** vs an identical control, pointing game, shift transfer |

Other folders:

- [`kaggle/analysis/`](kaggle/analysis) : local CPU scripts. `audit_checks.py` builds the group-sensitivity table,
  `analyse_cv.py` analyses the earlier pipeline's out-of-fold predictions (fusion, ensembles, confident
  learning), and `make_paper_data.py` / `make_paper_figures.py` export the numbers and figures used in the paper.
- [`kaggle/src/`](kaggle/src) : worker scripts for kernels [05](kaggle/src/rld05_worker.py) and [06](kaggle/src/rld06_worker.py). Training runs in a separate process per GPU, because
  forking from Jupyter deadlocked the data loader.
- [`kaggle/tools/py2nb.py`](kaggle/tools/py2nb.py) : converts the `.py` sources into `.ipynb` kernels.
- [`paper/`](paper) : manuscript source (`main.tex`, `refs.bib`), figures and the data behind them.
- [`Research_Plan.md`](Research_Plan.md), [`Related_Work_Matrix.md`](Related_Work_Matrix.md) : planning notes and the related-work comparison.

Notebooks 04 to 06 come from an **earlier pipeline** that reads the 1024 px originals, so the lesion-crop,
detector and heatmap comparisons use that pipeline's own global baseline and are not comparable to the
benchmark table to the third decimal. The paper says so explicitly.

---

## Reproducing the work

### How the notebooks depend on each other

Arrows come from each notebook's `kernel-metadata.json` (`kernel_sources`): an arrow means the downstream kernel
reads the upstream kernel's output. Only the main dependencies are drawn; the full list is in each metadata file.

```mermaid
flowchart LR
    D[(RiceLeafDiseaseBD v2)] --> N01
    N01["01 audit + folds<br/>CPU"] --> N10["10 preprocessing<br/>CPU"]
    N01 --> N03["03 cv resolution<br/>GPU"]
    N03 --> N04["04 lesion bench<br/>GPU"]
    N03 --> N05["05 detector pipeline<br/>GPU"]
    N05 --> N06["06 box supervised<br/>GPU"]
    N03 --> N07["07 EDA<br/>CPU"]
    N03 --> N09["09 XAI<br/>GPU"]
    N01 --> N02["02 baseline pilot<br/>GPU"]
    N10 --> N11["11 models<br/>GPU"]
    N10 --> N12["12 ablation<br/>GPU"]
    N10 --> N13["13 robustness<br/>GPU"]
    N11 --> N13
    N01 --> N13
    N10 --> N14["14 domain shift<br/>GPU"]
    N11 --> N14
    N10 --> N15["15 box guided<br/>GPU"]
    N11 --> N08["08 stats<br/>CPU"]
    N04 --> N08
    N07 --> N08
    N10 --> N08
    N01 --> N08
    X[(external datasets)] --> N14
    X --> N15
```

Notebooks 01, 07, 08 and 10 run on CPU with no internet. The rest need a GPU and internet.

### Steps

1. Create the Kaggle dataset `riceleafdiseasebd-dataset` from RiceLeafDiseaseBD **v2**. Use v2, not v1. Add the three
   external datasets listed under [Dataset](#dataset) for notebooks 14 and 15.
2. Run the kernels on Kaggle in dependency order, for example 01, 10, 11, then 12 to 15, and 08 last. Each
   notebook begins with a description of what it does and which inputs it needs.
3. Pull outputs with the Kaggle CLI, for example:
   ```powershell
   kaggle kernels output shahiismyname/rld-11-models -p kaggle/11_models/output
   ```
4. Regenerate paper numbers and figures with the scripts in `kaggle/analysis/`. They read the kernel outputs
   stored here, including the kernel 11 out-of-fold probabilities in `kaggle/11_models/output/runs/*.npz`.
   Run them from the `kaggle/` folder, since the scripts use relative paths.

### Environment

- **Hardware:** Kaggle Tesla T4 (16 GB), about 60 GPU-hours in total.
- **Software:** PyTorch and `timm` 1.0 on Kaggle's stock image. Notebook 05 installs `ultralytics` (YOLO11n) at
  run time. There is no `requirements.txt` because the notebooks run on Kaggle's image; for example, notebook 11
  prints the `timm` version it ran with.
- **Model weights:** trained checkpoints are **not** released. Out-of-fold probabilities (`.npy`/`.npz`) and
  per-run results are, which is enough to redo every statistic without retraining.
- **Reproducibility:** seeds are fixed per job. GPU training is still not bit-for-bit reproducible: single folds
  moved by up to 0.025 between two identical runs of the 1024 px pipeline, so expect small differences from the
  published numbers.

Note: the Kaggle kernels are private. The notebooks, outputs and `folds.csv` in this repository are the
released artefacts.

---

## Limitations

- **Grouping is a choice.** It rests on an 8-bit hash threshold and a 10 s gap. P1 still leaves 81% of test
  images with a same-class training image captured within 60 s, so 0.75 is better read as an *upper* estimate
  for new scenes. We did not retrain under other groupings.
- **One dataset, few sources.** One season, and only two capture sources can be told apart. The device label
  comes from file names and is tied to date and probably to the photographer, so the cause of the device drop
  cannot be isolated.
- **Single runs.** P2 and the external results are single training runs, and external scores may also reflect
  different class definitions between projects.
- **Labels and boxes are unverified.** No plant pathologist has checked the flagged labels or the v2 boxes,
  which look noisy in places. Lesion-crop and box-guidance results may change with corrected annotations.
- **One recipe.** All models share one training recipe, so per-model tuning could change the gaps.

---

## How to cite

The paper is a draft. Until it is published, please cite this repository. GitHub's **Cite this repository** button
(right sidebar) reads [`CITATION.cff`](CITATION.cff) and gives APA and BibTeX. Please also cite the dataset:
RiceLeafDiseaseBD v2, <https://doi.org/10.17632/86s4jzj2m4.2>.

---

## License

| What | Licence |
|---|---|
| **Code**: notebooks, `.py` sources, analysis and tool scripts | [MIT](LICENSE) |
| **Outputs, figures, splits and groups, notes, this README** | [CC BY 4.0](LICENSE-OUTPUTS.md) |

Credit the authors if you reuse the outputs. Figures that show dataset images stay attributed to the dataset's
authors, and any external-dataset images keep their original licences. Details are in
[`LICENSE-OUTPUTS.md`](LICENSE-OUTPUTS.md).

---

## Data and credits

- **Dataset:** RiceLeafDiseaseBD v2, CC BY 4.0, <https://doi.org/10.17632/86s4jzj2m4.2>. Please cite the dataset
  authors if you use it.
- **Authors and contributors:** [@sheikhhossainn](https://github.com/sheikhhossainn),
  [@Humaira022](https://github.com/Humaira022), [@mahihasan909-gif](https://github.com/mahihasan909-gif).
- **Compute:** Kaggle Notebooks (Tesla T4).
- **Code and derived data in this repository:** groups, folds, notebooks and figure data from this study.
  See [License](#license).
- Third-party reference papers used while writing are not redistributed here.
