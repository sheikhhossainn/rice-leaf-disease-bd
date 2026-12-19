# Figures in the single manuscript

Compile main.tex with pdfLaTeX, BibTeX and two further pdfLaTeX passes. This produces the complete manuscript, with all tables, figures, declarations and references in one PDF.

Run python scripts/build_all_figures.py from the paper directory to regenerate the six PDFs, editable SVGs and PNG previews. Edit figure_style.py for shared typography and colours. Regeneration replaces direct SVG edits. Photographs and some heatmap surfaces are raster content.

- Figure 1 uses build_primary.py and source/folds.csv. The six photographs were selected after sorting by stem with pandas groupby(label).sample(1, random_state=20261216).
- Figure 2 uses build_primary.py and source/folds.csv. The long-sequence threshold is more than ten photographs. The source B category is conv_DATE. Both bottom panels use within-class percentages.
- Figure 3 uses build_methods.py, folds.csv, method_example.csv, pipeline_trace.csv, pipeline_test.csv and weighting_summary.csv. The supplied PNG inputs in source/originals are illustrative replays. To regenerate them, install CPU PyTorch and run python scripts/method_inputs.py (seed 42). This reproduces the notebook transforms with new draws, not archived training batches. Run python output/review-revision/export_pipeline.py from the replication root to extract fold 0 histories and image 1518 probabilities.
- Figure 4 uses build_contrasts.py with source/weighting_summary.csv and source/group_size_accuracy.csv. Run check_group_size.py alongside check_weighting.py in the replication package and copy the regenerated tables into figures/visual/source before rebuilding. Run output/review-revision/single-paper-2026-12-18/check_weighting.py from the replication package to recompute all three scoring rules, paired intervals, component-omission ranges and covariance identities.
- Figures 5 and 6 use build_primary.py with confusion_best.csv and external_confusions.csv.

Retain the photograph attribution to Munna et al., CC BY 4.0, https://doi.org/10.17632/86s4jzj2m4.3.
