# Exact Kaggle inputs and run order

## Classification results (current paper)
Use `classification_results.ipynb` to reproduce and inspect the three saved-prediction analyses: group-size accuracy, weighting identities, and crossed window sizes. It runs the bundled scripts in `output/review-revision/single-paper-2026-12-18` and displays their CSV outputs. The repository includes the predictions and run metadata. Install the root requirements in your Jupyter environment. Run all cells in order from the repository root (or keep the repository checkout intact). The notebook records the input path and generated CSV names. These are classification analyses; the removed fusion analysis is not part of this workflow.

## Optional GPU retraining
Use review_validation.ipynb. Attach only the saved notebook output
https://www.kaggle.com/code/shahiismyname/rld-10-preprocessing
This output already contains folds.csv, cache384 and boxes_v2_remapped.csv.
Do not separately attach the audit output or upload another folds.csv.
Enable GPU and Internet.

First verify SMOKE=True, FOLDS=[0], PROTOCOL="group60", SEED=0.
For actual experiments set SMOKE=False, FOLDS=[0,1,2,3,4].
Run group60 for seeds 0,1,2, then group10, random and random_groupval for each seed.
For the sensitivity analyses include group2 and crossclass. Use the individual jobs under `jobs/` for the exact model, protocol and seed configurations, including Swin-T and ResNet-50.
Download and retain each version's output separately.
Partial fold runs do not report pooled scores. Do not combine smoke results with full results.
