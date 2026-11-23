# Related-Work Matrix: RiceLeafDiseaseBD Paper

Built 2026-11-09. Each row follows the fields the journal format asks for: methodology, dataset, models, result, limitation. Two extra columns, **Split** and **XAI**, hold the evidence for our research gap.

**Check column:**
- **V** = read on the paper page (abstract/full text).
- **S** = taken from search snippets or an indexed abstract only.

Before citing any **S** row, open the full text in Zotero and confirm the numbers. Pages we could not open automatically (Springer, MDPI, Nature login walls, and some PMC captcha pages) are marked *open manually*.

Abbreviations: TL = transfer learning; RS = random split; CV = cross-validation; n/s = not stated.

---

## A. Rice datasets and benchmarks (Bangladesh / field)

| # | Ref | Venue | Dataset (images / classes / setting) | Method | Best result | Split | XAI | Limitation | Check |
|---|---|---|---|---|---|---|---|---|---|
| A1 | Hossain et al., 2023, *Dhan-Shomadhan* | arXiv 2309.07515 | 1,106 / 5 (brown spot, leaf scald, blast, tungro, sheath blight) / field + white background, Dhaka | Dataset paper | n/s | n/s | – | Small; no benchmark protocol | V |
| A2 | Rimi et al., 2025, *RiceLeafBD* | arXiv 2501.08912 | 1,555 / 4 (healthy, BLB, brown spot, tungro) / field, Sylhet + Dhaka | Light CNN, InceptionNetV2, EfficientNetV2, MobileNetV2 (TL) | 91.5% acc (EfficientNetV2) | n/s | – | Small; single split | V |
| A3 | *BanglaRiceLeaf*, 2026 | Data in Brief (S2352340926005986) | 4,152 / 5 (BLB, BLS, sheath blight, leaf blast, healthy) / BRRI fields, Gazipur, 2023–24 | Xception, NASNetMobile, InceptionV3 | n/s in snippet | n/s | – | Baselines are CNN only | S, *open manually* |
| A4 | BRRI comprehensive rice leaf dataset, 2025 | Data in Brief (S2352340925007012) | 2,753 originals → ~19k augmented / 7 / BRRI field | Dataset + ML baselines | n/s | n/s | – | Ships pre-augmented copies (leakage risk if split after augmentation) | S |
| A5 | Petchiammal et al., 2023, *Paddy Doctor* | CODS-COMAD 2023 (10.1145/3570991.3570994) | 16,225 / 13 / field, India | CNN, VGG16, MobileNet, Xception, ResNet34 | F1 97.50% (ResNet34) | n/s | – | Single region; CNN only | V |
| A6 | Paul, 2026, *Cross-Dataset Generalization of Bangladeshi Rice Leaf Disease Classifiers* | arXiv 2609.31709 | RiceLeafBD + Dhan-Shomadhan + BRRI pest set, 5,419 / harmonised labels | 3 CNNs + DINOv2 linear probe; augmentation, AdaBN, leave-one-dataset-out | Macro-F1 0.719 within the same dataset vs **0.436 across datasets**; strong augmentation raises cross-dataset to 0.503 | 70/15/15 fixed seed + cross-dataset | – | Bangladesh only; small sets. **Key evidence for our P2–P4 protocol** | S (abstract) |

## B. CNN / transfer learning

| # | Ref | Venue | Dataset | Method | Best result | Split | XAI | Limitation | Check |
|---|---|---|---|---|---|---|---|---|---|
| B1 | Sethy et al., 2020 | *Comput. Electron. Agric.* 175, 105527 (10.1016/j.compag.2020.105527) | 5,932 / 4 (BLB, blast, brown spot, tungro) / field | 11–13 CNN deep features + SVM vs TL | F1 0.9838 (ResNet50 + SVM) | n/s (likely RS) | – | Feature extraction only; sources disagree on 11 vs 13 CNNs | S |
| B2 | Rahman et al., 2020 | *Biosystems Eng.* 194 (10.1016/j.biosystemseng.2020.03.020); arXiv 1812.01043 | 1,426 / 8 disease + pest classes / BRRI field | VGG16, InceptionV3 fine-tune; two-stage small CNN | 93.3% acc; 99% smaller than VGG16 | n/s | – | Complex backgrounds hurt; small data | V |
| B3 | Yuan et al., 2024, *TRiP* | *Front. Plant Sci.* 14, 1255015 | IP102 rice subset 6,175 / 6 (+ PlantVillage pre-training) | SENet TL; VGG16/ResNet50/Inception | 95.73% acc; macro-F1 0.901 | RS 7:3 + 10-fold | – | No variance or significance tests | V |
| B4 | Upadhyay et al., 2025 | *J. Phytopathology* (10.1111/jph.70092) | Kaggle 2,550 / 5 | SqueezeNet TL | 99.30% acc | n/s | – | Small curated set | S |
| B5 | Rodrigo et al., 2024 | arXiv 2412.07182 (WCASET) | n/s | MobileViTV2_050 TL vs baseline CNN | 99.6% (broad set), 93.14% (baseline set) | n/s | – | Data and split undocumented | V |
| B6 | Mia et al., 2026 | arXiv 2603.25006 | Roboflow RLD 3,712 / 6 | InceptionV3 / DenseNet201 / EfficientNetB0 + ArcFace + Center loss | 99.6% acc, F1 99.66 | RS stratified 2973/489/250 | – | Random split near ceiling (likely inflated) | V |

## C. Hybrid CNN–Transformer

| # | Ref | Venue | Dataset | Method | Best result | Split | XAI | Limitation | Check |
|---|---|---|---|---|---|---|---|---|---|
| C1 | Sennan et al., 2025 | *Front. Plant Sci.* 16, 1711700 | Kaggle 3,345 + Mendeley 4,684 → 7,364 / 6 | ViT-B/16 + ResNet18 feature concat | 94.4% acc, F1 0.942, AUC 0.985 | RS 70/30; augmentation used to balance classes | – | Errors on minority classes; mixed sources | V |
| C2 | Tharani Pavithra & Baranidharan, 2024 | *IJCMEM* 12(1), 35–43 | ~8,000 (1,500 own + Kaggle/UCI) / 6 | ViT + CNN block | 100% acc (precision 93.84) | n/s | – | Inconsistent metrics; split n/s | V |
| C3 | Al-Falluji & Albahar, 2025 | *Discover Computing* (10.1007/s10791-025-09799-5) | 3-class set; 5-class 10,165 | ResNet50, ViT, "hybrid" ConvNeXt | 100% (3-class); 90.69% ResNet50 (5-class) | n/s | Grad-CAM, LIME, SHAP, attention + **IoU/faithfulness** | "Hybrid" is not a true CNN–ViT hybrid | S, *open manually* |
| C4 | Chakrabarty et al., 2024 | *Ecological Informatics* | rice leaf | Lightweight CNN + transformer | P/R/F1 0.97/0.96/0.97 | n/s | LIME | Qualitative XAI only | S |
| C5 | CNN–ViT hybrid for plant leaf disease, 2025 | *Complex Intell. Syst.* (10.1007/s40747-024-01764-x) | Multi-crop | Pre-trained CNN features + ViT + MLP | n/s | n/s | n/s | Not rice-specific | S, *open manually* |

## D. Feature fusion and ensembles

| # | Ref | Venue | Dataset | Method | Best result | Split | XAI | Limitation | Check |
|---|---|---|---|---|---|---|---|---|---|
| D1 | *Rice leaf disease classification using a fusion vision approach*, 2025 | *Sci. Rep.* (10.1038/s41598-025-87800-3) | n/s | Multi-model fusion (VGG19 features + LightGBM reported) | ~97.8% (verify) | n/s | n/s | – | S, *open manually* |
| D2 | *Deep learning-based automatic diagnosis of rice leaf diseases using ensemble CNN models*, 2025 | *Sci. Rep.* (10.1038/s41598-025-13079-z) | 4-class + 6-class sets | Ensemble (MobileNetV2, DenseNet121, …) | 99.45% (4-class); 91% (6-class) | n/s | n/s | Big drop on the harder 6-class set | S, *open manually* |
| D3 | *Twin CNN framework with feature fusion*, 2025 | *J. Big Data* (10.1186/s40537-025-01148-z) | rice leaf | VGG16 + ResNet50 + InceptionV3 multi-scale fusion + PCA | 96.8% (vs stacking 96.2%) | n/s | n/s | Fusion and stacking differ by < 1 pt | S, *open manually* |
| D4 | *Rice Disease Classification Using a Stacked Ensemble of Deep CNNs*, 2025 | *Sustainability* 17(1), 124 (10.3390/su17010124) | rice | Stacked deep-CNN ensemble | 96.10% (vs plain stacking 93.89%, voting 94.23%) | n/s | n/s | Heavy compute | S, *open manually* |
| D5 | Upadhyay et al., 2026, *AMFF-Hybrid Net* | *Sci. Rep.* 16, 20345 (10.1038/s41598-026-52534-3) | Kaggle 2,550 / 5 | Modified VGG16 + ResNet50 adaptive feature fusion; Otsu background removal | 98.5% acc, F1 98.5 | 70/30 per class; **augmentation after split** | – | Small; no significance tests; no external test | V |
| D6 | Fan et al., 2025, *YOLOv11-MSDFF-RiceD* | *Front. Plant Sci.* 16, 1543986 | 13,464 (after augmentation) / 4 / UAV + phone field | Multi-scale dynamic fusion detector + pruning | mAP@0.5 89.8% (tables conflict: 90.4%) | 70/20/10, **augmentation before split** | – | Misses lesions < 10 px; leakage | V |

## E. Graph neural networks (plant images)

| # | Ref | Venue | Dataset | Method | Best result | Split | XAI | Limitation | Check |
|---|---|---|---|---|---|---|---|---|---|
| E1 | Sundhar et al., 2025 | *Front. Plant Sci.* 16, 1569821; arXiv 2504.04764 | Apple 480/3, potato 1,200/3, sugarcane 2,521/5 | SLIC (50 superpixels) RAG + hybrid GCN–GAT | Apple F1 0.982; sugarcane 0.880 | RS 80/20 | – | Static graph; small sets; abstract and tables disagree | V |
| E2 | Elumalai et al., 2026, *AE-GNN* | *Sci. Rep.* 16, 24871 (10.1038/s41598-026-54574-1) | 4,510 / 15 (spinach, curry leaves) | SLIC + kNN graph, GCN + attention | 97.2% test; 5-fold 96.84 ± 0.26 | ~70/30 + 5-fold | Attention, Grad-CAM | Conflicting numbers; superpixel kNN misses irregular lesions | V |
| E3 | *AdjLeafGNN*, 2026 | *Sci. Rep.* (10.1038/s41598-026-45061-8) | leaf disease spread | CNN + GNN hybrid | 98.88 ± 0.33% acc (5-fold) | 5-fold | n/s | Train 98.9% vs val 91.2% (overfit) | S, *open manually* |
| E4 | Arecanut GNN + Bat algorithm, 2026 | *Sci. Rep.* (10.1038/s41598-026-46535-5) | arecanut | Pixel/superpixel graph + GNN + Bat-optimised hyperparameters | 98.45% acc, F1 95.05 | n/s | n/s | Metaheuristic tuning cost | S |

*Gap:* no GNN study on rice, and none uses lesion boxes to supervise graph nodes.

## F. Self-supervised / semi-supervised (agriculture)

| # | Ref | Venue | Dataset | Method | Best result | Split | XAI | Limitation | Check |
|---|---|---|---|---|---|---|---|---|---|
| F1 | Li & Chao, 2021 | *Plant Methods* 17, 68 (10.1186/s13007-021-00770-1) | PlantVillage, 38 classes | Semi-supervised few-shot, iterative pseudo-labelling | 0.974 (100-shot); +4.6% from unlabeled data | Class splits, 10 repeats | – | Lab images; single dataset | V |
| F2 | Mamun et al., 2025, *PSMamba* | arXiv 2512.14309 | PlantVillage, PlantDoc (2,598/28 field), Citrus | Self-supervised Vision Mamba, dual-student distillation | PlantDoc 95.64%; DINO 93.12 / MAE 92.94 baselines | n/s | Grad-CAM, t-SNE | Split undocumented; no latency | V |
| F3 | *Unified self-supervised framework for lab and in-field plant disease images*, 2025 | *Electronics* 14(17), 3410 (10.3390/electronics14173410) | PlantDoc, PlantVillage | BYOL + masked image modelling + contrastive; vs SimCLR, DINOv2 | SOTA claimed | n/s | n/s | Not rice | S, *open manually* |

*Gap:* no rice study measures label efficiency with grouped splits, or adapts a foundation model (DINOv2) to the domain with self-supervised pre-training.

## G. Explainability

| # | Ref | Venue | Dataset | Method | Best result | Split | XAI | Limitation | Check |
|---|---|---|---|---|---|---|---|---|---|
| G1 | *Evaluation of DL models using XAI with qualitative and quantitative analysis for rice leaf disease detection*, 2025 | PMC12397440 (*Sci. Rep.*, verify) | rice leaf | Several CNNs + LIME | Measures LIME maps against lesion regions: IoU, Dice, Jaccard | n/s | LIME (quantitative) | How the ground-truth masks were made is unclear | S, *open manually* |
| G2 | Few-shot crop disease detection (rice, sugarcane), 2026 | *Sci. Rep.* (10.1038/s41598-026-37501-2) | rice + sugarcane | CNN features, few-shot | n/s | n/s | Grad-CAM, SHAP | Qualitative | S |
| G3 | = C3 (Al-Falluji & Albahar) | | | | | | IoU + faithfulness on CAMs | | |

*Gap:* nobody uses **expert bounding boxes** as ground truth to score XAI, or to train attention ("right for the right reasons").

## H. Leakage, bias, shortcut learning

| # | Ref | Venue | Finding | Check |
|---|---|---|---|---|
| H1 | Noyan, 2022 | arXiv 2206.04374 | Only 8 background pixels of PlantVillage images give 49.0% accuracy (chance = 2.6%), so the dataset contains shortcuts | V |
| H2 | *Data Leakage in Agricultural Object Detection Studies*, 2026 | Research Square rs-11368884 | Augmenting before the split inflates mAP50 by up to 66 points (tomato disease, rice pest) | S |
| H3 | Joeres et al., 2025, *DataSAIL* | *Nature Communications* (PMC11978981) | Leakage-reduced splitting by similarity clustering; NP-hard, heuristic solver | V |
| H4 | = A6 (Paul, 2026) | arXiv 2609.31709 | Cross-dataset macro-F1 gap of 0.39 on Bangladeshi rice | S |

## I. Lightweight / deployment

| # | Ref | Venue | Dataset | Method | Best result | Split | XAI | Deployment | Check |
|---|---|---|---|---|---|---|---|---|---|
| I1 | Masud et al., 2026, *IoT-RiceMobileNet* | *PLoS ONE* 21(9), e0356383 | 7,092 / 6 (773 own field + Kaggle); 14,758 multi-source | MobileNetV2 (last 35 layers fine-tuned) vs VGG16/ResNet50/InceptionV3 | 99.19% test; 5-fold 98.04% | **Split at source-image level before augmentation**; stratified 5/10-fold | Grad-CAM | ESP32-CAM + Android + FastAPI/AWS, 516 ms. Authors note field test of only 10 images and no ablation or significance tests | V |
| I2 | Hoang et al., 2025 | arXiv 2512.22239 | rice seed + rice/potato/coffee/corn leaf | Multi-objective hybrid knowledge distillation (ResNet18 → 1.07M-param student) | 98.56% (teacher 98.65%), 0.68 GFLOPs | n/s | – | Edge-ready model; not deployed | V |
| I2b | = C2/B5 mobile claims | | | | | | | | |

## J. Reviews (use in the Introduction)
- Ning et al., 2023. *CNN in rice disease recognition: accuracy, speed and lightweight.* *Front. Plant Sci.* 14, 1269371. Names three field-wide problems: too much training data needed, limited accuracy, high compute. **V**
- *Vision Transformers in Precision Agriculture: A Comprehensive Survey*, arXiv 2504.21706 (lists a lightweight CNN–transformer at 96.22% on Dhan-Shomadhan). **S**
- *AI-Powered Detection of Rice Leaf Diseases: A Survey of CNN Architectures and Attention-Based Methods*, 2025 (ResearchGate 398304296). **S**
- *Deep Learning Based Models for Paddy Disease Identification and Classification: A Systematic Survey* (ResearchGate 381792909). **S**

---

## Synthesis: what the matrix shows (this becomes Section 2.8, "Research Gap")

1. **Optimistic evaluation is the norm.** Most of the 30+ studies report a single random split or do not state the split. Several augment before splitting (A4, D6, H2). None groups near-duplicate or burst images. Accuracy ≥ 99% is common (B4, B5, B6, C2, D2, I1). Yet the only cross-dataset study (A6) finds macro-F1 collapses from 0.72 to 0.44. **→ Our P1–P4 protocol and leakage table.**
2. **Hybrids are shallow.** CNN–ViT models are mostly late concatenation (C1, C5) or mislabelled (C3). No study uses bidirectional cross-attention fusion with field-scale evaluation. **→ BCAF.**
3. **GNNs are untested on rice** and use static, unsupervised superpixel graphs (E1, E2). **→ SGR branch with box-supervised lesion nodes.**
4. **Unlabeled field data goes unused.** Self-supervised plant studies use PlantVillage/PlantDoc (F1–F3). None adapts a foundation model to rice or reports a label-efficiency curve under grouped splits. **→ SSL adaptation + FixMatch curve.**
5. **XAI is mostly qualitative.** Only C3 and G1 measure it, and both use ad-hoc masks. Nobody uses expert bounding boxes. **→ Pointing game / CAM–box IoU, and box-aligned attention training.**
6. **Deployment claims lack rigor.** I1 has a field test of 10 images; others are "suitable for mobile" without latency numbers. **→ CPU/ONNX-INT8 latency, a calibration (ECE) check, and an app.**
7. **No published results on RiceLeafDiseaseBD** (searched 2026-11-09; only two GitHub YOLO repos). **→ First benchmark.**

### Draft Table 1 for the paper (shortened; pick 15–20 rows)
Columns: *Ref | Year | Dataset (img/cls) | Method | Result | Split | XAI | Limitation*.
Suggested rows: A2, A5, A6, B1, B2, B3, B6, C1, C3, C4, D2, D3, D5, E1, E2, F2, G1, I1, I2. Our work goes in the last row.

---

## Foundational references to cite (methods; all standard, verify the bib entries via Google Scholar "Cite → BibTeX")
| Topic | Reference |
|---|---|
| ViT | Dosovitskiy et al., ICLR 2021 |
| Swin | Liu et al., ICCV 2021 |
| ConvNeXt V2 | Woo et al., CVPR 2023 |
| EfficientNetV2 | Tan & Le, ICML 2021 |
| MobileNetV3 | Howard et al., ICCV 2019 |
| DeiT | Touvron et al., ICML 2021 |
| MaxViT | Tu et al., ECCV 2022 |
| DINO | Caron et al., ICCV 2021 |
| DINOv2 | Oquab et al., TMLR 2024 |
| MAE | He et al., CVPR 2022 |
| SimCLR | Chen et al., ICML 2020 |
| FixMatch | Sohn et al., NeurIPS 2020 |
| GCN | Kipf & Welling, ICLR 2017 |
| GATv2 | Brody et al., ICLR 2022 |
| Vision GNN (ViG) | Han et al., NeurIPS 2022 |
| SLIC | Achanta et al., IEEE TPAMI 2012 |
| CLAHE | Zuiderveld, Graphics Gems IV, 1994 |
| Focal loss | Lin et al., ICCV 2017 |
| Class-balanced loss | Cui et al., CVPR 2019 |
| CutMix | Yun et al., ICCV 2019 |
| Grad-CAM | Selvaraju et al., ICCV 2017 |
| Grad-CAM++ | Chattopadhay et al., WACV 2018 |
| Attention rollout | Abnar & Zuidema, ACL 2020 |
| Right for the Right Reasons | Ross et al., IJCAI 2017 |
| Pointing game | Zhang et al., ECCV 2016 / IJCV 2018 |
| Shortcut learning | Geirhos et al., *Nature Machine Intelligence* 2020 |
| Leakage crisis | Kapoor & Narayanan, *Patterns* 2023 |
| PlantVillage | Mohanty et al., *Front. Plant Sci.* 2016 |
| PlantDoc | Singh et al., CODS-COMAD 2020 |
| Calibration (ECE) | Guo et al., ICML 2017 |
| McNemar for classifiers | Dietterich, *Neural Computation* 1998 |
| Holm correction | Holm, *Scand. J. Statistics* 1979 |
| Dataset | Munna et al., Mendeley Data 2026, doi:10.17632/86s4jzj2m4.3 |

**Count:** 37 application/benchmark entries plus 33 foundational references, about 70 in total (the sample paper had 73).

## To-do before writing Section 2
1. Open every **S** / *open manually* row (university proxy or Sci-Hub) and fill the missing split, number and limitation fields.
2. Import everything into Zotero (Better BibTeX → `refs.bib` for Overleaf).
3. Add 3–5 papers that appear after today, using a Google Scholar alert on "rice leaf disease" + transformer / GNN / self-supervised.
