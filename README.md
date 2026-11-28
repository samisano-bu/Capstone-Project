# Clinical Prediction Tools: Which Ones Are Worth Building?

DX799 Data Science Capstone, Boston University (Fall 2026). Sean Amisano.

This project tests four proposed clinical prediction tools on public data and recommends which ones a hospital analytics team should fund:

| Tool | Data | Result |
|---|---|---|
| Breast biopsy malignancy flag | Breast Cancer Wisconsin (Diagnostic), 569 FNA samples | ROC-AUC above 0.995 for six of seven models; with a cutoff set for safety, logistic regression caught 52 of 53 test cancers |
| Heart disease risk flag | Cleveland heart disease data, 302 patients after cleaning | Logistic regression ROC-AUC 0.921 (95% CI 0.849–0.974), once the reversed labels in the public copy were fixed |
| Cholesterol estimator | Same heart data | Not predictable (best test R² 0.043) |
| Cancer registry mortality model | Brazilian cancer registry, about 209,000 records | ROC-AUC fell from 0.969 to 0.931 after removing a recording artifact (death-certificate-only cases) |

## Repository contents

**Milestones One and Two (notebooks)**
- `DX799-ModC-Milestone1-Amisano-Sean.ipynb`: data loading, cleaning, and exploratory analysis for all three datasets.
- `Week08_KNN.ipynb`, `Week09_GradientBoosting.ipynb`, `Week10_KMeans_Silhouette.ipynb`, `Week11_DBSCAN_Hierarchical.ipynb`, `Week12_EDA_and_Synthesis.ipynb`: Milestone Two modeling and clustering.

**Final report (scripts)**
- `analysis.py`: retunes every breast cancer classifier on one shared test split; fits the heart models on the corrected and cleaned data; computes bootstrap confidence intervals, Brier scores, and high-sensitivity cutoffs. Writes `results.json`.
- `nested.py`: nested, repeated cross-validation. Run `python nested.py bc` and `python nested.py heart`. The heart run also repeats the procedure on the data as used in Milestone Two. Writes `nested_bc.json` and `nested_heart.json`.
- `make_m3_figures.py`: Technical Report Figures 1–4, 7, and 8. Registry and tuning-grid panels are rebuilt from the numbers printed in the Milestone Two notebooks; their computed values are logged to `fig_log.json`.
- `figs.py`: Technical Report Figures 5 and 6 (uncertainty, clinical results).
- `figs_nt.py`: the four Non-technical Report figures.
- `build_final.py`, `build_nt.py`, `dx.py`, `highlight.py`: assemble the final Word document from the submitted Milestone Three file. They also highlight every change since Milestone Three. These need the Milestone Three .docx, which is not in this repository.
- `results.json`, `nested_bc.json`, `nested_heart.json`, `fig_log.json`: saved outputs, so the figures can be redrawn without rerunning the models.

## Data

- **Breast cancer:** loaded with `sklearn.datasets.load_breast_cancer()`; no download needed.
- **Heart disease:** `heart.csv` (303 rows, 14 columns) is the widely shared Kaggle/GitHub copy of the Cleveland data. In this copy `target = 1` means *no* disease; `analysis.py` reverses it. The Milestone One notebook loads this data from OpenML (`heart-disease`, version 1); `heart.csv` reproduces its results.
- **Brazilian cancer registry:** `cancer_data_eng.csv` from Kaggle (`joaopedromedeiros/cancer-data-brazil`). The Milestone One notebook downloads it with `kagglehub`. It is not stored here because of its size.

## Reproducing the results

```bash
pip install -r requirements.txt
python analysis.py          # about 3 minutes
python nested.py bc         # slower
python nested.py heart
python make_m3_figures.py
python figs.py
python figs_nt.py           # figures are written to ./figs
```

Run `make_m3_figures.py` before `figs.py`: both write `fig5_results_clinical.png`, and the `figs.py` version is the final Figure 6. The file names keep the Milestone Three numbering. In the final Technical Report, `fig8_uncertainty.png` is Figure 5, `fig5_results_clinical.png` is Figure 6, `fig6_registry_results.png` is Figure 7, and `fig7_unsupervised.png` is Figure 8. `fig9_cutoff_calibration.png` is an extra diagnostic not used in the report.

Random seeds are fixed (`random_state = 42`). A clean clone reproduces `results.json` exactly.
