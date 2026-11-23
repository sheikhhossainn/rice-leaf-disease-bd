# Research Plan: RiceLeafDiseaseBD Journal Paper

> Goal: a top-5 faculty-sponsored paper. It should follow `Journal_Paper_Format.pdf`, match the patterns of the sponsored sample paper (*ViX-MangoEFormer*, MDPI *Computers* 2025, 14, 171), and fix the weaknesses a strict reviewer would find in it.
> Prepared 2026-11-09.

---

## 0. TL;DR

1. **Dataset:** RiceLeafDiseaseBD (Mendeley `86s4jzj2m4` **v2** — decided 2026-11-09, CC BY 4.0). It has 9,769 field smartphone images in 6 classes at 1024×1024, with YOLO lesion bounding boxes. It was released in 2026, so almost no published benchmark exists yet. Being first is our biggest advantage.
2. **Hidden problem I found in the metadata:** more than 55% of the images were taken less than 1 s after the previous image (burst shots). Capture date and filename/device convention are also strongly tied to class. A random split will leak near-duplicates and give inflated, meaningless results of about 99.9%. **Leakage-free evaluation is our main rigor contribution.**
3. **Proposed model:** **LG-RiceFormer**, a lesion-guided hybrid CNN–ViT built from these parts:
   - cross-attention feature fusion,
   - a superpixel graph (GNN) reasoning branch,
   - box-supervised attention, using the bounding boxes so the model looks at real lesions,
   - domain-adaptive self-supervised pre-training.
   It uses all four faculty method sheets (Hybrid, Fusion, GNN, SSL/Semi) as one coherent design, not four unrelated experiments.
4. **What makes it stand out from the sample paper:**
   - quantitative XAI (Grad-CAM–box agreement), not just pictures
   - grouped / temporal / device-held-out validation
   - a label-efficiency curve (semi-supervised)
   - cross-dataset tests
   - an edge-deployable web app
   - honest statistics
5. **Decision (2026-11-09):** use **v2** (the Kaggle copy) for everything. Remap box class IDs from the class folder. Cite the v2 DOI `10.17632/86s4jzj2m4.2`. See §2.3.

---

## 1. Pattern extraction: why the sample paper got sponsored and published

### 1.1 Publication facts
| Item | Value | Lesson |
|---|---|---|
| Venue | MDPI *Computers* (Scopus/ESCI, open access) | MDPI is fast and accepts applied-DL papers if they are complete |
| Timeline | Received 29 Mar → Revised 22 Apr → Accepted 28 Apr → Published 2 May 2025 | **One revision round in about 30 days.** A complete first submission avoids long review cycles |
| Length | 37 pages, about 23 figures, 11 tables, **73 references** | Journals reward thoroughness: many visuals and many baselines |
| Authors | 10, across several institutions (US + BD + Canada) | International co-authorship and a senior corresponding author help |

### 1.2 Structural pattern (copy this skeleton)
1. **Title** = `ModelName: [Technique A]–[Technique B] and [Technique C] Approach for [Task] with Explainable AI`. It is descriptive and keyword-rich (ViT, EfficientFormer, Stacking Ensemble, XAI).
2. **Abstract (~230 words)** follows this sequence: domain impact → why manual inspection fails → limits of earlier DL (imbalance, generalization, interpretability) → proposed model + a strong *in-house benchmark* (stack ensemble) → XAI → dataset size → **two headline numbers (F1 99.78%, MCC 99.34%)** → augmentation finding → cross-domain test → deployed web app → impact sentence.
3. **Introduction** follows this pattern:
   - a paragraph full of numbers (USD 30B revenue, 30% yield loss, 65% expert accuracy, 30 min per tree, 37% of farms with access), each figure cited
   - a paragraph walking through each method family (CNN → TL → ensemble → ViT), stating one limitation for each
   - a "research gaps" paragraph (small/regional data, imbalance, black-box models, ViT compute, apps without XAI)
   - objectives as bullets, Figure 1 (pipeline overview), a "unlike existing… our…" novelty paragraph
   - **5 contribution bullets**, and a roadmap paragraph
4. **Related Work** has thematic subsections (TL → Ensemble/Hybrid → ViT → XAI → Deployment → *Summary of Limitations & Gap*). Every subsection ends with a *limitation that the proposed model solves*.
5. **Methodology:**
   - data description per dataset with a **sample grid per class**
   - preprocessing written with **equations** (bilinear resize, anisotropic diffusion, min–max)
   - an augmentation **table + figure**, a class-distribution bar chart, and a split-distribution chart
   - handcrafted features (GLCM, Eqs. 4–8)
   - **each baseline with its own architecture figure**
   - ensemble **pseudocode (Algorithm 1)**
   - proposed architecture figure + module-detail figure
   - training-parameter **table with search ranges and selected values**
   - metric equations
6. **Results:**
   - master table (mean ± std, 10-fold) per dataset
   - augmented vs. non-augmented tables, plus an improvement bar chart
   - class-wise tables
   - **paired t-test p-value tables**
   - cross-crop generalization table
   - learning curves (loss/acc/recall/precision)
   - radar chart (time/complexity/speed)
   - **class-wise Grad-CAM grid with a symptom-level narrative** (e.g. "attention on yellow halos near the midrib")
   - web-app screenshot
   - **SOTA table with "XAI" and "Application" columns** (the proposed model is the only row with Yes/Yes)
7. **Discussion** covers: why it works (architectural reasoning), compute numbers (<120 ms/img, 18.7 GB training), honest limitations, and concrete future work (domain adaptation, LRP, quantization, IoT).
8. **Back matter (MDPI):** Author Contributions (CRediT), Funding, IRB, Data Availability, Conflicts.

### 1.3 Why faculty liked it: the scoring signals to replicate
- **A full comparison story:** individual TL models → ensemble → proposed model. The proposed model beats a *strong* in-house ensemble, not only weak baselines.
- **Many evaluation views:** balanced vs. imbalanced, augmented vs. not, class-wise, statistical tests, cross-domain.
- **Practical impact:** a web app with probabilities plus a heatmap.
- **XAI tied to domain knowledge:** each heatmap is explained in plant-pathology terms.
- **Dense quantitative intro** and a clean contributions list.

### 1.4 Weaknesses in the sample paper we must NOT repeat (reviewers at CEA / Smart Agri Tech / Plant Methods will catch them)
| Weakness | Our fix |
|---|---|
| Merged datasets that **already contained augmented copies** (D1: 1,800→4,000; D2: 2,336→12,730), so copies appear in both train and test, which inflates scores | Deduplicate with perceptual hashing (pHash) and **group-aware splits** (§3) |
| D1 and D3 class-wise tables are nearly **identical**, which looks fabricated | Generate every number automatically from logs; publish notebooks |
| α = 0.005 stated, yet p ≈ 0.05 still called "significant" | Pre-register α = 0.05 with a Holm–Bonferroni correction, and report effect sizes |
| No confusion matrix, no ROC/PR curves, no accuracy/macro-F1 | Include all items the format requires (§6) |
| XAI is only qualitative | **Quantitative XAI** against the ground-truth boxes (pointing game, IoU, deletion AUC) |
| "Flatten layer as meta-learner" (it has no parameters, so it is not a learner); CapsuleNet "9×9 input", "10 capsules for 8 classes" | Describe methods correctly and check each claim against the code |
| GLCM fusion claimed to help, but no ablation | A **full ablation** for every component |
| Radar chart with subjective "complexity 5.0" scores | Report real Params, GFLOPs, ms/img (GPU+CPU), and peak memory |
| Hyperparameter table misaligned (ranges in wrong rows) | Proofread tables; write the paper in LaTeX/Overleaf |

---

## 2. Dataset deep-dive (from the metadata xlsx, the README, and the Mendeley API)

### 2.1 Facts
| Property | Value |
|---|---|
| Source | Mendeley Data, DOI `10.17632/86s4jzj2m4.3`, CC BY 4.0, Independent University Bangladesh (13 authors) |
| Images | 9,769 JPG, standardized to 1024×1024. Originals were mostly 1200×1600 or 1600×1200, with some 3060×4080 / 1920×2560 |
| Devices | CMF Phone 2 Pro (50 MP), Google Pixel 5 |
| Location / time | Gazipur, Dhaka; 1 Apr – 3 May 2025, with most images from 23 Apr – 3 May |
| Varieties | BRRI dhan28, BRRI dhan29 |
| Annotations | YOLO boxes on diseased regions. v3 reports 21,460 verified boxes; κ = 0.82 expert agreement |
| Splits | **None provided.** We define them, which is a chance to set the benchmark protocol |

### 2.2 Class distribution: the README's "balanced" claim is false
| Class | Images | % |
|---|---|---|
| Rice Tungro | 2,244 | 23.0 |
| Brown Spot | 2,178 | 22.3 |
| Sheath Blight | 1,722 | 17.6 |
| Healthy | 1,575 | 16.1 |
| Blast | 1,326 | 13.6 |
| **Leaf Smut** | **724** | **7.4** |

The imbalance ratio is **3.1 : 1**. Leaf Smut is the minority class. So report macro-F1, MCC, balanced accuracy, and PR curves, and use class-balanced focal loss.

### 2.3 Version warning: the Kaggle copy is probably not v3
Evidence:
- The Kaggle README is 8,049 B, but the Mendeley v3 README is 11,997 B.
- Annotation_Protocol.pdf is 137 KB on Kaggle, but 174 KB on Mendeley.
- The Kaggle README says "v1.0" and "76,150 boxes", while v3 says "21,460 verified boxes, **corrected coordinates, corrected class IDs, rotation-consistent images**".
- The Kaggle metadata lacks the device/severity/growth-stage columns that v3 advertises.

**Decision (2026-11-09): stay on v2.** Audit confirmed v2 box IDs are wrong (Tungro = 3 = Leaf Smut, Sheath Blight = 4). Fix: overwrite every box's class ID with its image's folder class (one class per image). v2 has 70,067 boxes vs v3's 21,460 verified, so v2 boxes are noisier; treat them as weak lesion supervision and say so in Limitations. Paper states "v2" explicitly and cites `10.17632/86s4jzj2m4.2`.

### 2.4 Leakage and shortcut risks: this becomes a contribution
Analysis of `Original_Filename` timestamps:
- **5,432 images (55.6%)** were taken ≤1 s after the previous one, and 8,837 (90%) within ≤10 s. 4,360 images share an exact same-second timestamp. 2,412 have `_01/_02` burst suffixes. So they form **≈924 capture sessions** (10-s gap rule), and one session holds up to 413 images.
- **Date is confounded with class.** For example, 1,213 / 2,178 Brown Spot images are from 2 May, and 977 / 1,722 Sheath Blight images are from 3 May. 2 Apr and 4 Apr are almost all Healthy.
- **Filename convention (a likely proxy for the device) is confounded with class.** For Sheath Blight, 1,485 images use `YYYYMMDD_` and only 237 use `IMG…`. For Brown Spot, 602 use `YYYYMMDD_` and 1,560 use `IMG…`.
- **Orientation is confounded with class.** 88% of Sheath Blight images are landscape, but only 35% of Brown Spot images. The non-uniform resize from 1200×1600 to 1024×1024 then leaves class-specific stretching artifacts.
- **Tiny lesions.** README examples show box widths ≈0.005–0.05, which is 5–50 px at 1024. At 224 px, Brown Spot/Blast lesions shrink to **1–10 px**. **Input resolution matters**, so use ≥384 px and/or lesion crops.

Implication: a naive random split gives about 99.9% accuracy, which reviewers increasingly reject. We report **4 protocols** (§3.2), show the gap, and claim the leakage-free numbers. This is the "honest benchmark" story that strong venues reward.

---

## 3. Data pipeline

### 3.1 Cleaning
1. Fix EXIF orientation (v3 already does this). Remove 9 duplicate original filenames.
2. **Find near-duplicates:** compute pHash + DINOv2 cosine similarity, and cluster at pHash Hamming ≤ 8 or cosine ≥ 0.95. Merge each cluster with its timestamp session to form a `group_id`.
3. Report how many exact and near-duplicates were found. This fills one table.

### 3.2 Evaluation protocols (all stratified by class, grouped by `group_id`)
| Protocol | Purpose |
|---|---|
| P0 Random 5-fold (images) | Only to *show* the inflation. Never claimed as a result |
| **P1 StratifiedGroupKFold, 5 folds** (sessions + near-dup clusters) | **Main result.** Report mean ± std and 95% CI |
| P2 Temporal hold-out: train on dates ≤ 29 Apr, test on 30 Apr – 3 May | Robustness to field/time shift |
| P3 Device/convention hold-out: train on `IMG…`, test on `YYYYMMDD_…`, and the reverse | Robustness to device shift |
| P4 Cross-dataset zero-shot on overlapping classes (e.g. Sethy *Rice Leaf Disease Image Samples*, Mendeley; RiceLeafBD `kx9rx8p2mz`: Brown Spot / Tungro / Blast / Healthy; verify availability) | External generalization; this matches the sample paper's "cross-crop" table but is stronger |

Hyperparameters are tuned only on an inner grouped validation split within each training fold. **Augmentation is applied only on-the-fly to the training fold.**

### 3.3 Preprocessing (each step documented with an equation, as in the sample paper)
- **Letterbox resize** (keeps aspect ratio) to 384 for the main model; compare against squash-resize and against 224 in the ablation.
- **CLAHE on the L channel (Lab)**, compared against anisotropic diffusion. Lesion contrast in field light matters more than denoising.
- ImageNet mean/std normalization.
- **Shortcut probe:** retrain the best baseline on (a) images with the box regions masked out and (b) background only. If accuracy stays well above chance (16.7%), this measures dataset bias. It makes an excellent discussion figure.

### 3.4 Augmentation (train fold only; table + figure)
- RandomResizedCrop (0.6–1.0), flips, rotation ±30°, ColorJitter (b/c/s 0.2, hue 0.03), Gaussian blur/noise, RandAugment (n = 2, m = 9).
- **Lesion-aware CutMix/Copy-Paste:** paste lesion boxes from the minority classes (Leaf Smut) onto other leaves of the same class.
- Mixup/CutMix (α = 0.2–1.0).
- Balanced sampler, or class-balanced focal loss (β = 0.999, γ = 2).

---

## 4. Method analysis: the four faculty sheets

| Sheet | Strength for this dataset | Risk | Decision |
|---|---|---|---|
| **Hybrid (CNN + Transformer / CNN + ML)** | CNN catches tiny local lesions; ViT models global leaf context (Tungro yellowing, Sheath Blight large lesions) | Common; a hybrid alone is not novel | **Core backbone** |
| **Fusion (feature / late / stacking)** | Fusing CNN and ViT tokens; stacking gives a strong in-house competitor (as MangoNet-Stack did) | Plain concat is weak | **Cross-attention feature fusion** (proposed) + **stacking ensemble** (baseline) + Exp A–D comparison table |
| **GNN (superpixel graph)** | Lesions are irregular regions, and the graph links distant lesions; node attention is interpretable | A standalone superpixel GCN is weak (~70–85%) | **Auxiliary graph-reasoning branch** on CNN features, plus a standalone GCN baseline |
| **SSL / Semi (DINO/MAE, FixMatch)** | 9.7k unlabeled in-domain images; labels are costly in agriculture | Long pre-training on Kaggle | **Light domain-adaptive continued pre-training** of DINOv2-S, plus a **label-efficiency experiment** (FixMatch) |

**Conclusion:** we merge all four into one model, where each part has a job justified by the data. The ablation then shows what each part adds. Faculty see their method sheets used, and reviewers see one coherent model.

---

## 5. Proposed model: LG-RiceFormer

**Candidate title:**
> *LG-RiceFormer: A Lesion-Guided Hybrid CNN–Vision Transformer with Superpixel Graph Reasoning and Self-Supervised Domain Adaptation for Explainable Rice Leaf Disease Recognition under Leakage-Free Field Evaluation*

Alternative: *RiceGraphFormer: Box-Supervised Attention and Graph-Fused Hybrid Transformer for Trustworthy Rice Leaf Disease Diagnosis*

### 5.1 Architecture
```
Input 384×384 (letterbox, CLAHE)
 ├─ Branch L (local):  ConvNeXtV2-Tiny / EfficientNetV2-S  → F_c (stride 16, 24×24×C)
 ├─ Branch G (global): DINOv2 ViT-S/14 (rice-domain SSL-adapted) → tokens T_v (27×27×384)
 │
 ├─ Bi-directional Cross-Attention Fusion (BCAF):
 │     F_c' = F_c + MHA(Q=F_c, K,V=T_v);  T_v' = T_v + MHA(Q=T_v, K,V=F_c)
 │     z_fuse = σ(g)·GAP(F_c') + (1−σ(g))·CLS(T_v')     (learned gate g)
 │
 ├─ Superpixel Graph Reasoning (SGR):
 │     SLIC (n≈150) → node x_i = [masked-avg(F_c') ‖ Lab mean/std ‖ LBP/GLCM(4)] 
 │     edges = RAG adjacency ∪ kNN(k=8, feature space); 2× GATv2 → attention pooling → z_graph
 │     node head: lesion/non-lesion (target from YOLO box overlap ≥30%)
 │
 └─ Head: MLP([z_fuse ‖ z_graph]) → 6 classes
```

### 5.2 Loss
`L = L_CBFocal(y) + λ1·BCE_node(lesion) + λ2·L_align + λ3·L_KD(optional)`
- `L_align` (**box-supervised attention**): for diseased images, maximize the share of Grad-CAM/attention-rollout mass inside the union of boxes, i.e. `1 − Σ_in A / Σ A`, in the style of "Right for the Right Reasons". Healthy images get no penalty.
- Start with λ1 = 0.3 and λ2 = 0.1, and check sensitivity over {0, 0.05, 0.1, 0.3, 0.5}.

### 5.3 Training recipe
| Stage | Setting |
|---|---|
| S0 SSL adaptation | DINOv2-S continued DINO/iBOT pre-training on all train-fold images (labels unused), 384-px crops, 30–50 epochs, AdamW lr 5e-5, batch 64 + grad-accum. Report it as "domain-adaptive SSL" |
| S1 Fine-tune | AdamW, lr 1e-4 (heads) / 2e-5 (backbones, layer-wise decay 0.75), wd 0.05, cosine + 3-epoch warmup, 40 epochs, AMP, batch 32, EMA, early stop on val macro-F1 |
| Search space (table with ranges, as in the sample paper) | lr {1e-5, 3e-5, 1e-4, 3e-4}, batch {16, 32, 64}, input {224, 320, 384, 448}, superpixels {50, 100, 150, 250}, λ1/λ2 grid, optimizer {AdamW, SGD, LAMB} |
| Seeds | 3 seeds × 5 folds for the main model; 5 folds for baselines |

### 5.4 Why it should win (this text goes in the Discussion)
- High resolution plus the CNN branch keeps 5–50 px lesions that 224-px ViTs lose.
- The ViT branch with SSL domain adaptation captures whole-leaf discoloration (Tungro) and large lesions (Sheath Blight). It also handles field backgrounds better than ImageNet-only features.
- The graph links scattered lesion regions (Blast/Brown Spot lesions occur in many separate spots) and the node head uses the box supervision. This reduces Blast ↔ Brown Spot confusion, which is the expected hardest pair.
- Box-aligned attention suppresses background/device shortcuts (§2.4). This should show as the **smallest drop on P2/P3**.

---

## 6. Experiments: the full list, mapped to format requirements

### 6.1 Baselines (≥12; all under the same protocol P1, same input, same augmentation)
- **CNN:** ResNet-50, DenseNet-121, EfficientNetV2-S, ConvNeXtV2-T, MobileNetV3-L (edge).
- **Transformer / hybrid:** ViT-B/16, DeiT-S, Swin-T, MaxViT-T, EfficientFormerV2-S2 (as in the sample paper), MambaVision-T or EfficientViT (a 2025–26 trend).
- **Foundation:** DINOv2-S linear probe and full fine-tune.
- **Hybrid sheet Exp B:** EfficientNetV2 features → XGBoost / SVM.
- **Fusion sheet Exp A–D:** early (channel concat of CLAHE + RGB), feature concat, weighted late fusion, **stacking ensemble (RiceNet-Stack, LR meta-learner on out-of-fold probabilities)**. This is the strong in-house competitor, mirroring MangoNet-Stack.
- **GNN guide:** standalone SLIC-GCN / GAT (Lab + centroid + CNN node features).

### 6.2 Results the format requires: where each one goes
| Format item | Our artifact |
|---|---|
| Master quantitative table | Acc, Precision, Recall, macro-F1, weighted-F1, Specificity, Balanced Acc, MCC, Cohen's κ, ROC-AUC, PR-AUC; mean ± std (P1) |
| Train/val curves | Loss and acc versus epoch for the proposed model + 2 baselines |
| Confusion matrix | Annotated heatmap (counts + %), proposed vs. best baseline |
| ROC (OvR + micro/macro) | AUC in the legend |
| PR curves | Required because of the imbalance (Leaf Smut) |
| Grouped bar chart | Acc/P/R/F1 for all models |
| Ablation table | Remove: SSL-adapt, CNN branch, ViT branch, BCAF (→ concat), SGR graph, node loss, L_align, focal (→ CE), 384 → 224, letterbox → squash, CLAHE |
| Class-wise table | P/R/F1/Specificity per class |
| CV table | Per-fold metrics, mean ± std, 95% CI (t-dist and bootstrap) |
| Significance table | McNemar (on pooled OOF predictions) + paired t-test / Wilcoxon over 15 fold-seed runs, with Holm correction and Cohen's d |
| Hyperparameter sensitivity | Line plots: superpixels n, λ1, λ2, input size, lr |
| Qualitative/XAI | Grad-CAM, Grad-CAM++, attention rollout, **graph node-importance overlay**, t-SNE/UMAP of embeddings, correct/incorrect sample grid |
| **Quantitative XAI (new)** | Pointing game, energy-based pointing game, CAM–box IoU@τ, deletion/insertion AUC: proposed vs. baselines |
| Compute table | Params, GFLOPs, train time/fold, GPU ms/img, CPU ms/img, ONNX-INT8 ms/img, peak VRAM |
| Leakage table (new) | P0 vs. P1 vs. P2 vs. P3 for 3 models, showing the inflation gap |
| Label-efficiency (SSL sheet) | Macro-F1 at 5/10/25/50/100% labels: supervised vs. FixMatch vs. SSL-adapt + FixMatch (line plot) |
| Calibration | ECE + reliability diagram, before and after temperature scaling (supports deployment trust) |
| Cross-dataset (P4) | Table on overlapping classes |
| SOTA table | Dataset, images, classes, method, protocol (random/grouped), Acc/F1, XAI (Y/N), App (Y/N), limitation; our model is the last row |

### 6.3 Optional extras (if time allows)
- YOLO11-n lesion detection on the v3 boxes → **severity score** (% lesion area). Add it to the app as a "severity" output.
- Knowledge distillation of LG-RiceFormer into MobileNetV3 for Android/TFLite.

---

## 7. Figures & tables plan (target ≈ 20 figures, ≈ 15 tables)

**Figures**
1. Graphical overview pipeline (Fig. 1; must look professional: draw.io or Figma, consistent palette)
2. Sample grid, 6 classes × 4 images, with symptom callouts
3. Class distribution bar chart + capture-date × class heatmap (shows the confound)
4. Leakage illustration: burst near-duplicates (pHash pairs) + session timeline
5. Split distribution per fold (stacked bars)
6. Preprocessing steps (original → letterbox → CLAHE)
7. Augmentation examples, including lesion copy-paste
8. LG-RiceFormer architecture (full)
9. BCAF module detail + SGR graph construction (SLIC overlay with nodes/edges, coloured by lesion target)
10. Stacking ensemble diagram + Algorithm 1 pseudocode
11. Learning curves
12. Grouped bar chart across models
13. Confusion matrices (proposed vs. best baseline)
14. ROC + PR curves
15. Ablation waterfall chart
16. Hyperparameter sensitivity lines
17. Label-efficiency curve
18. Grad-CAM / rollout / graph-node grid per class + quantitative XAI bar chart
19. t-SNE/UMAP embeddings
20. Accuracy–latency–params bubble chart (replaces the subjective radar chart)
21. Reliability diagram
22. Web app screenshot (upload → class, probabilities, heatmap, severity)

**Visual style:** vector PDF/SVG, Times/Helvetica at 8–10 pt, one colour-blind-safe palette (e.g. Okabe-Ito) used everywhere, error bars on all bars, and the same model order in every chart and table.

---

## 8. Writing blueprint (format + sample-paper pattern)

- **Abstract (220–250 words, 7 parts):** rice importance + yield loss → gap (models are evaluated on leaky random splits, attention is not tied to lesions, unlabeled field data goes unused) → LG-RiceFormer (one line per component) → RiceLeafDiseaseBD 9,769 field images, 6 classes, grouped 5-fold → 12+ baselines + stacking ensemble → **macro-F1 / MCC / balanced accuracy under P1, plus the drop under P2/P3**, pointing-game score, latency → significance sentence.
- **Keywords (6–8):** rice leaf disease; vision transformer; graph neural network; self-supervised learning; explainable AI; data leakage; precision agriculture.
- **Introduction (900–1,200 words):**
  - a numbers paragraph (Bangladesh rice share of GDP/calories, blast/tungro yield losses; FAO/IRRI/BRRI sources, all cited)
  - the manual diagnosis problem
  - a walk through method families with their limits
  - **the gap, including the leakage issue**
  - objectives, Fig. 1
  - **5–6 numbered contributions**:
    1. leakage-free benchmark protocol and audit
    2. LG-RiceFormer
    3. box-supervised attention plus quantitative XAI
    4. SSL label efficiency
    5. cross-domain robustness
    6. deployed app + open code
  - roadmap
- **Related Work:** 2.1 CNN/TL rice disease; 2.2 hybrid CNN–ViT; 2.3 fusion & ensembles; 2.4 GNN for plant images; 2.5 SSL/semi for agriculture; 2.6 XAI & leakage/shortcut learning in plant datasets; 2.7 deployment. Add a **summary table** (Ref, Year, Dataset, Images/Classes, Method, Result, Split protocol, XAI, Limitation) with **25+ papers from 2022–2026**, and end with a gap paragraph.
- **References:** 60–75 (the sample paper had 73), mostly 2022–2026, IEEE or MDPI style, managed in Zotero. Must-cite: the dataset DOI, DINOv2, ConvNeXtV2, ViT, Swin, GATv2, SLIC, FixMatch, Grad-CAM, "Right for the Right Reasons", PlantVillage bias, augmentation-leakage studies, DataSAIL.
- **Consistency rule:** every number in the Abstract and Conclusion is copied from the generated results tables (script-generated LaTeX tables).
- **Pre-submission:** Grammarly/QuillBot, iThenticate similarity < 15%, a check against the target journal's author guidelines, and the MDPI back-matter sections.

### Target venues (in order)
1. *Computers and Electronics in Agriculture* (Elsevier, Q1, top). The leakage-free protocol and graph/SSL novelty give us a real chance.
2. *Smart Agricultural Technology* / *Plant Methods* / *Frontiers in Plant Science*
3. MDPI *Agriculture* / *Plants* / *Computers* (the sample paper's venue; fast, safe fallback)

---

## 9. Implementation plan (Kaggle, ~30 GPU-h/week)

### 9.1 Repo layout
```
src/  data.py (groups, folds, letterbox/CLAHE, aug)  models/ (lg_riceformer.py, baselines.py, graph.py)
      train.py (timm + PyG, AMP, EMA)  ssl_adapt.py  fixmatch.py  xai.py  metrics.py  stats.py  export_onnx.py
configs/*.yaml   notebooks/ (Kaggle, one per experiment)   results/ (json logs → auto LaTeX tables/figures)   app/ (Gradio)
```
Libraries: PyTorch 2.x, timm, torch_geometric, scikit-image (SLIC), pytorch-grad-cam, imagehash, albumentations, scikit-learn, statsmodels, xgboost, onnxruntime, gradio.

### 9.2 Compute budget (estimates on a T4/P100 at 384 px with AMP)
- Preprocess once: letterbox to 448 and cache as a Kaggle dataset (~1.5 GB) to avoid decoding 1024-px JPGs each epoch. Precompute SLIC maps.
- One baseline × 5 folds × 40 epochs ≈ 2–3 GPU-h → 13 baselines ≈ 30–35 h.
- SSL adaptation ≈ 6–8 h. Proposed model 3 seeds × 5 folds ≈ 12 h. Ablations (11) at 1 seed ≈ 20 h. P2/P3/P4 + label-efficiency ≈ 10 h.
- **Total ≈ 90–100 GPU-h**, which is 3–4 weeks of Kaggle quota. To save time, run ablations on 3 folds and use several team Kaggle accounts in parallel.

### 9.3 Timeline (8 weeks)
| Week | Deliverable |
|---|---|
| 1 | Data audit on v2 (done) (dedup, groups, confounds); folds frozen in `folds.csv`; Figs. 2–5 |
| 2 | Baseline pipeline; 5 CNN baselines on P1; P0 vs. P1 leakage table |
| 3 | Transformer + foundation + stacking + XGBoost + GCN baselines |
| 4 | SSL adaptation; LG-RiceFormer v1; first ablations |
| 5 | Box-alignment loss + graph node loss tuning; full ablation + sensitivity |
| 6 | P2/P3/P4, label-efficiency, quantitative XAI, calibration, compute table, stats tests |
| 7 | Gradio app + ONNX-INT8; all figures; write Methods + Results |
| 8 | Intro, Related Work (25+ papers), Discussion, Conclusion; internal review; submit |

---

## 10. Risk register
| Risk | Mitigation |
|---|---|
| Grouped-split scores come out lower than "99.8%" papers | That is the point: we show those papers' protocols inflate scores (leakage table), and we also report P0 for comparison, clearly labelled |
| Proposed model doesn't beat the stacking ensemble | It still wins on robustness (P2/P3), XAI alignment, and latency. Frame the result as multi-objective |
| Kaggle quota runs out | Cache data, use 3-fold ablations, split runs across team accounts |
| v3 boxes are unavailable or unreliable | The graph node loss and L_align fall back to weak lesion pseudo-labels from CAM thresholding (still novel) |
| Overlap with a competing 2026 paper on the same data | Move fast; post a preprint on arXiv/Research Square at submission |

---

## 11. Immediate next steps
1. ~~Re-upload v3~~ Staying on v2; remap box IDs from folders.
2. Build `folds.csv`: pHash + session groups → StratifiedGroupKFold (seed 42), plus the P2/P3 splits. Commit and freeze it.
3. Run ConvNeXtV2-T on P0 vs. P1 at 224 vs. 384 (4 runs). This gives the first two headline findings within a few days.
4. Start the related-work matrix (Zotero + summary table) in parallel.

## 12. Prior work on the same dataset (searched 2026-11-09)

**Result: no peer-reviewed paper or preprint reports results on RiceLeafDiseaseBD.** No data-descriptor article (e.g. Data in Brief) was found either. Only hobby or engineering repositories use it:

| Source | Uses this dataset? | Model | Reported results | Split |
|---|---|---|---|---|
| GitHub ParthSamarth/Rice-Guard | Yes (dataset card copied; v1 with 76,150 boxes) | YOLOv8 + CNN | None published | Not stated |
| GitHub yenHunter/Chasher-Disha PR #4 (merged 12 Oct 2026) | Yes (v3, 21,460 boxes) | YOLOv8n, 640 px, 100 epochs | None yet (target mAP@0.5 ≥ 0.80) | Not stated |

**Implications**
- **We are first.** Our paper becomes the reference benchmark for this dataset, so we should claim that explicitly in the contributions and release `folds.csv` so others reuse our protocol.
- **Speed matters.** People are already training YOLO models on this data, so a paper could appear within months. Post an arXiv preprint at submission.
- **The SOTA table cannot list results on the same dataset.** Fill it as follows:
  1. **Our re-implemented baselines on the same protocol** (12+ models). Reviewers accept these as the main comparison.
  2. **Published rice-leaf papers on other Bangladeshi/field datasets**, with a "Dataset" column and a footnote that results are not directly comparable.
  3. **Cross-dataset row (P4):** our model tested on the external datasets those papers used, which allows some direct comparison.
- **The README cites a dataset paper "corresponding data paper" that we could not find.** Check again on Google Scholar, ResearchGate and the authors' profiles just before submission. Cite the Mendeley v2 DOI (`10.17632/86s4jzj2m4.2`), the version we used.

**Closest related work to read and cite** (same country, field images, overlapping classes):
- *Cross-Dataset Generalization of Bangladeshi Rice Leaf Disease Classifiers: Benchmark, Diagnosis, and Mitigation* (2026, ResearchGate 413762599). **Most important:** it reports large accuracy drops across 3 Bangladeshi datasets, which supports our P2/P3/P4 story. The full text is blocked to automated fetch, so download it manually.
- *BanglaRiceLeaf* (Data in Brief 2026; 4,152 images, 5 classes, BRRI Gazipur; Xception/NASNetMobile/InceptionV3).
- *RiceLeafBD* (arXiv 2501.08912; 1,555 field images, 4 classes; transfer learning).
- *Dhan-Shomadhan* (1,106 images; brown spot, scald, blast, tungro, sheath blight). Good candidate for the P4 external test.
- BRRI comprehensive rice leaf dataset (Data in Brief 2025, S2352340925007012; 2,753 originals augmented to about 19k). This is an example of the augmented-before-split leakage risk.
- *Angular-Compactness Dual Loss* (arXiv 2603.25006, 2026; Roboflow RLD, 6 classes; ArcFace + Center loss, 99.6% accuracy, random stratified split). Use it as an example of inflated random-split numbers.
- *IoT-RiceMobileNet* (PLOS ONE, lightweight MobileNetV2); *Multi-objective hybrid knowledge distillation* (arXiv 2512.22239); Al-Falluji & Albahar (Discover Computing 2025; ResNet50/ViT/ConvNeXt + Grad-CAM/LIME/SHAP); Chakrabarty et al. (Ecological Informatics 2024; CNN + transformer + LIME).

**Next step for related work:** build the 25+ paper matrix in Zotero using Google Scholar queries such as `rice leaf disease` + {vision transformer, hybrid, GNN, self-supervised, explainable} for 2022–2026. Also set a Google Scholar alert on the dataset DOI to catch any competing paper.

---

### Sources used
- Dataset page: https://data.mendeley.com/datasets/86s4jzj2m4/3 (and the Mendeley public API metadata)
- Related rice datasets: https://data.mendeley.com/datasets/kx9rx8p2mz/1 , https://arxiv.org/pdf/2501.08912
- Leakage / shortcut literature: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11978981/ (DataSAIL), https://sotaverified.org/papers/uncovering-bias-in-the-plantvillage-dataset
- Recent hybrid rice-disease work: https://doaj.org/article/6791e5439aab4e6dbcc9904ddd84ec85 , https://doaj.org/article/a3c2b9c04da74da6896915f9c9eeb7d6
- Local: `Sample paper.pdf`, `Journal_Paper_Format.pdf`, `Methods/*.pdf`, Kaggle `Dataset metadata.xlsx` + `README.md`

## 13. Baseline results (2026-11-09; ConvNeXtV2-T, fold 0, seed 42, 12 epochs, v2, 448-px cache)

| Run | Acc | Macro-F1 | MCC | Weakest class (F1) |
|---|---|---|---|---|
| P0 random, 224 | 0.873 | 0.854 | 0.845 | Leaf Smut 0.69 |
| P1 grouped, 224 | 0.777 | 0.757 | 0.728 | Leaf Smut 0.54 |
| P0 random, 384 | 0.904 | 0.890 | 0.882 | Leaf Smut 0.77 |
| P1 grouped, 384 | 0.768 | 0.739 | 0.719 | Leaf Smut 0.45 |
| P2 temporal, 384 | 0.786 | 0.597 | 0.706 | Leaf Smut 0.14, Blast 0.35 |
| P3 device, 384 | 0.631 | 0.604 | 0.564 | Leaf Smut 0.40 |

Takeaways:
- A random split inflates macro-F1 by **+9.7 points at 224 px and +15.1 points at 384 px**. This is the paper's headline finding on leakage.
- The gain from 384 px shows up **only under leakage**. Under the grouped split, 384 px is not better than 224 px. Higher resolution helps the model memorise near-duplicates, not see lesions. Caveats: a single fold, and the 448-px cache limits fine detail.
- Under temporal and device shift, macro-F1 falls to about 0.60. Leaf Smut and Blast collapse. This motivates the lesion-aware branch, class-balanced focal loss and domain-adaptive SSL.
- Compute: 200 GPU-min for the 6 runs.

Next:
1. Five-fold P1 with 3 seeds, for confidence intervals.
2. A higher-resolution cache (1024 px, or lesion crops) to test resolution fairly.
3. Class-balanced focal loss.

## 14. Grouped 5-fold CV and resolution study (2026-11-09; ConvNeXtV2-T, original 1024-px images, 2×T4, 240 min)

| Input | Acc (mean ± SD) | Macro-F1 | MCC | Min/run |
|---|---|---|---|---|
| 224 | 0.776 ± 0.005 | **0.748 ± 0.010** | 0.726 ± 0.005 | ~19 |
| 384 | 0.774 ± 0.017 | 0.744 ± 0.014 | 0.725 ± 0.018 | ~51 |
| 512 (fold 0 only) | 0.766 | 0.735 | 0.713 | 75 |

- **Resolution does not help whole-image classification.** 224 = 384 ≥ 512, so the extra pixels go unused. The global model plateaus at a macro-F1 of about 0.75.
- Confusion (summed over the 5 folds at 224) sits among the **spot-type diseases**:
  - Blast is classified correctly only 64% of the time. When wrong, it goes to Brown Spot 14%, Leaf Smut 11% and Tungro 10%.
  - Leaf Smut is correct only 56% of the time and goes to Brown Spot 23%.
  - Healthy and Sheath Blight are at about 0.88–0.89 recall.
- Interpretation: the discriminative cue is the morphology of lesions that cover only a few pixels, and a global CNN cannot resolve it from a downscaled whole leaf. This **directly motivates the lesion-aware design.** Decision: the global branch uses 224 px, and a lesion-crop branch supplies the detail.
- The box remap is verified. All 70,067 v2 boxes matched an image. The original ID → folder class mapping confirms the bug (ID 3 is used by both Leaf Smut 3,885 and Tungro 14,762, and ID 4 is Sheath Blight). The output is `boxes_v2_remapped.csv` in kernel rld-03.

Next (kernel 04):
- (a) A lesion-crop "oracle" that uses the ground-truth boxes, to measure how much lesion detail recovers.
- (b) A backbone benchmark under P1 at 224 px, for comparison Table X.

## 15. Decision plan after kernel 04 (written 2026-11-10, before results)

Kernel 04 v3 has two parts: (a) a lesion-crop oracle using the ground-truth boxes, and (b) a 7-backbone benchmark. Both use P1, 5 folds, 224 px. Reference point: the global ConvNeXtV2-T has a macro-F1 of 0.748 ± 0.010.

**Step A (always, CPU/local):**
- Build Table X: mean ± SD over the 5 folds for every backbone, plus params.
- Paired tests across folds against ConvNeXtV2-T, with Holm correction. Pooled McNemar test on the out-of-fold predictions.
- Per-class F1 heatmap, Fig. Y.
- Label-noise check: confident learning on the out-of-fold probabilities, together with the 139 cross-class near-duplicate pairs. This gives a table of suspected mislabels.

**Step B (depends on the oracle result):**

| Oracle macro-F1 vs 0.748 | Meaning | Next kernel |
|---|---|---|
| ≥ +5 points | Lesion detail is the missing signal | **05: two-stage pipeline.** Per fold: train YOLO11n on the remapped train boxes. A crop classifier is trained on GT crops and scores the detector's crops. Late fusion with the global probabilities. This gives the realistic (non-oracle) numbers, and the result becomes the core of LG-RiceFormer. |
| +1 to +5 points | Partial gain | Same as kernel 05, plus a learned fusion (BCAF) so the global context and the lesion cues complement each other |
| ≤ +1 point | Ceiling comes from label noise or ambiguity, not resolution | Pivot: clean the labels with confident learning, then retrain. Domain-adaptive DINOv2 SSL. Emphasise the protocol and benchmark contribution |

**Step C:** use the strongest backbone from Table X as the global branch if it beats ConvNeXtV2-T significantly. Otherwise keep ConvNeXtV2-T, which is cheaper.

**Rules:**
- Kaggle allows 2 batch GPU sessions at once.
- `kaggle kernels status` reports only the newest version. Never re-push while a version is running; use `kaggle kernels output <ref>/<version>`.
- Download only `results.json` and the logs.

## 16. Kernel 04 results: backbones, lesion-crop oracle, fusion, label noise (2026-11-10)

All runs: P1 grouped 5-fold, 224 px, identical recipe. Local analysis: `kaggle/analysis/analyse_cv.py`, saved to `analysis_results.json`.

**Table X, backbones.** p-values vs ConvNeXtV2-T: paired t-test over folds (Holm-corrected) and pooled McNemar test.

| Model | Params (M) | Macro-F1 | Acc | MCC | t-test p (Holm) | McNemar p |
|---|---|---|---|---|---|---|
| ConvNeXtV2-T | 27.9 | **0.748 ± 0.010** | 0.776 | 0.727 | – | – |
| Swin-T | 27.5 | 0.740 ± 0.014 | 0.773 | 0.721 | 0.25 (n.s.) | 0.36 |
| ResNet-50 | 23.5 | 0.713 ± 0.024 | 0.759 | 0.706 | 0.044 | 2e-5 |
| DINOv2 ViT-S/14 | 21.6 | 0.711 ± 0.014 | 0.751 | 0.694 | 0.007 | 2e-10 |
| EfficientNetV2-S | 20.2 | 0.705 ± 0.013 | 0.745 | 0.688 | 0.007 | 3e-14 |
| MobileNetV3-L | 4.2 | 0.644 ± 0.014 | 0.694 | 0.625 | 0.002 | ≈0 |
| EfficientNet-B0 | 4.0 | 0.638 ± 0.023 | 0.674 | 0.602 | 0.002 | ≈0 |
| Ensemble of 5 global models | ~121 | 0.758 ± 0.016 | | | | |

**Lesion crops, using the ground-truth boxes (oracle):**
- Crops alone score **0.617 ± 0.026**, below the global model. Leaf Smut drops to 0.25 and Blast to 0.45, because a crop loses the leaf-level context.
- **Global + crop late fusion scores 0.769 ± 0.011.** That is +2.1 points (paired t p = 0.013; McNemar 500 vs 233 discordant, p = 9e-23).
  - The fusion weight is about 0.55, chosen on the other folds (nested).
  - It beats the 5-model ensemble with only 2 models. The two branches are **complementary**: context comes from the global branch, morphology from the crops.
  - Per-class gains: Healthy +4.9, Tungro +3.7, Brown Spot +2.4, Blast +1.9 points. Leaf Smut is flat.
  - Caveat: the oracle uses GT boxes. Part of the Healthy gain may come from "no boxes means random crops". A realistic version needs a detector (kernel 05).
- Decision (§15 row 2, a +1 to +5 point gain): **build the two-stage pipeline with a lesion detector, then add a learned fusion (BCAF).** Swin-T is not significantly different from ConvNeXtV2-T, so keep ConvNeXtV2-T as the global branch.

**Label noise (confident learning on the out-of-fold probabilities of the 5-model ensemble):**
- **844 of 9,769 (8.6%)** are suspected label issues. They concentrate in Blast↔Leaf Smut↔Brown Spot and in Tungro→Blast/Brown Spot.
- 22 of the 184 images in cross-class near-duplicate pairs are also flagged. Candidates are in `kaggle/analysis/label_noise_candidates.csv`.
- With flagged images excluded, ConvNeXtV2-T reaches 0.818 and the ensemble 0.841. This is optimistic and circular (the same model flags and scores), so treat it only as evidence that a large share of the ceiling is label noise.
- Paper use: a label-quality section, plus expert re-check of a random sample of 100 flagged images if the authors or a plant pathologist can help. Option: noise-robust training (e.g. GCE or co-teaching) as an ablation.

## 17. Kernel 05: realistic detector pipeline (2026-11-10; folds 0–3, fold 4 skipped by the time budget)

| Fold | Det mAP50 | Det recall | Test images with ≥1 detection | Crop F1 (detected) | Crop F1 (GT boxes) |
|---|---|---|---|---|---|
| 0 | 0.177 | 0.205 | 51% | 0.588 | 0.651 |
| 1 | 0.184 | 0.208 | 45% | 0.564 | 0.611 |
| 2 | 0.148 | 0.183 | 43% | 0.572 | 0.647 |
| 3 | 0.211 | 0.218 | 36% | 0.546 | 0.589 |

Fusion with the global ConvNeXtV2-T (folds 0–3; weight chosen on the other folds):

| Crops from | Crop alone | Global | **Global + crop** | Paired t p | McNemar |
|---|---|---|---|---|---|
| YOLO11n detections | 0.567 ± 0.018 | 0.747 ± 0.011 | 0.746 ± 0.012 | 0.69 | 85 vs 83, p = 0.94 |
| GT boxes (oracle) | 0.625 ± 0.030 | 0.747 ± 0.011 | **0.774 ± 0.013** | 0.013 | 411 vs 161, p = 2e-25 |

Interpretation:
- **The lesion branch helps only if localisation is good.** The oracle gain is reproducible (+2.7 points), but YOLO11n on v2 boxes cannot localise. Its mAP50 is about 0.18 and recall about 0.21.
- With conf ≥ 0.15, 55% of test images get no detection, and Sheath Blight and Tungro are rarely detected (9–16% and 32–53% of images). So the crops fall back to random ones.
- Likely causes:
  - The v2 boxes are noisy (70k boxes, against 21k verified ones in v3).
  - The lesions are tiny: a median of 15–27 px at 1024 is only 10–17 px at 640.
  - Only 25 epochs.
- This is a publishable finding in itself: *box-level detail is complementary, but detectors trained on the dataset's boxes are too weak to deliver it at test time.*

**Kernel 06 plan (after the weekly GPU-quota reset; about 29 of 30 h are used):**
1. **Box-supervised global model (no detector needed at test time).** ConvNeXtV2-T with an auxiliary lesion-heatmap head on stage-3 features (14×14 at 224). It is trained with BCE against box-coverage masks, with augmentations that transform the boxes (crop and flip). Five folds, about 25 min each. This is "learning where to look", the planned L_align.
2. **Heatmap-guided crops.** Take the top-8 peaks of that heatmap and score them with the kernel 05 crop classifiers (folds 0–3; fold 4 is trained). This replaces YOLO with the model's own attention.
3. **YOLO low-conf rescue.** Re-run the saved YOLO weights at conf 0.01 and always take the top 8 boxes, so no image falls back to random crops. Inference only.
4. Complete fold 4 of kernel 05.

Then fuse offline as before. Decision rule: if 1 or 2 gives a significant gain over 0.747, that becomes the LG-RiceFormer lesion branch. If not, the paper's contribution is the protocol, the leakage finding, the benchmark, the label-noise finding, and the oracle analysis, and the model section uses the best realistic fusion.

## 18. Kernel 06 pilot: box supervision, heatmap crops, YOLO top-8 (2026-11-11; folds 0–1 only, about 70 min)

| Model (folds 0, 1) | Macro-F1 | Mean |
|---|---|---|
| Global, kernel 03 (reference) | 0.759, 0.744 | 0.752 |
| Global, kernel 06 control (λ = 0, box-aware augmentation) | 0.764, 0.736 | 0.750 |
| **Global + box-heatmap loss (λ = 0.5)** | 0.738, 0.742 | **0.740**, no gain |
| Crops at heatmap peaks | 0.324, 0.360 | **0.342**. Crops collapse to Tungro or Sheath Blight: off-lesion or background regions. |
| Crops at YOLO top-8 (conf 0.01) | 0.587, 0.580 | 0.584 |
| Crops at GT boxes (oracle) | 0.651, 0.611 | 0.631 |

Nested fusion with the global model:
- YOLO top-8 gives 0.747. Heatmap crops give 0.750. **GT crops give 0.766–0.769.**
- Two global ConvNeXt models with different augmentation, combined, give 0.763. The gain comes from ensembling, not from boxes.

Findings:
- The heatmap head **does** learn localisation: the pointing game is 0.54–0.56, against 0.06–0.08 for the untrained control head. But localisation supervision **does not improve classification**, and its peaks are poor crop centres.
- Every realistic way of finding lesions (YOLO conf 0.15, YOLO top-8, own heatmap) gives **0 gain**. Only GT boxes give +2–3 points. The lesion signal is real, but it can't be found reliably from the **v2 boxes**: 70k noisy boxes and a detector mAP50 of about 0.18.

**Decision needed (user):**
- **A. Switch the box source to v3** (21,460 verified boxes, corrected coordinates and IDs). Retrain the detector (1024 px, longer) and repeat kernel 05. This is the only realistic route to the +2–3 point lesion gain the oracle shows. Images and labels would also move to v3, so the audit, folds and kernels 02–06 would need re-running (about 20 GPU-h). Cite `.3`.
- **B. Stay on v2 and pivot the contribution.** The paper becomes a rigorous benchmark and data-quality paper:
  - leakage protocol: random-split inflation of +10 to +15 points
  - temporal and device shift
  - 7-backbone benchmark with statistics
  - label-noise analysis: 8.6% flagged
  - oracle analysis: lesion detail is complementary only with accurate localisation
  - a practical model: a ConvNeXtV2-T + Swin-T ensemble, with noise-robust training (confident-learning relabel, or GCE) as the method contribution
