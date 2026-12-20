# AlgerianSchizophreniaAnalysis (v2.0)

Reproducible pharmaco-metabolic stratification, covariate-adjusted case-control evaluation, and cross-sectional biomarker discrimination in an Algerian schizophrenia cohort (*n* = 200 patients; *n* = 1,000 community/hospital controls; Department of Psychiatry, Frantz Fanon Hospital, Blida, Algeria).

## Overview of v2.0 Peer-Review Revisions

This release incorporates a complete methodological and data-quality revision addressing peer review:

1. **Laboratory Unit Harmonization & Outlier Quality Control (`src/data_loader.py`)**
   - **White Blood Cells (WBC)**: Harmonized from raw laboratory reporting (`×10 cells/µL`) to standard SI units (`×10³/µL`; cohort mean `7.26 ± 2.65 ×10³/µL`).
   - **Serum Creatinine**: Corrected unit label from `µmol/L` to the actual Algerian/French clinical chemistry unit **`mg/L`** (cohort mean `11.0 ± 6.1 mg/L`, equivalent to `97.2 ± 53.9 µmol/L`, conversion factor `× 8.84`).
   - **Platelets Outlier QC**: Flagged and median-imputed a single physiologically impossible data-entry error (`Lab_Code = 76`, raw value `3,303 ×10³/µL`; second-highest cohort value `461 ×10³/µL`) alongside extreme control hemoglobin/hematocrit entry errors (`>200 g/L` / `>60%`). Both cleaned and raw-data sensitivity analyses are reported.
   - **Hypertension vs. CVD**: Corrected reporting of hypertension (`19.0%`, *n* = 38) vs. cardiovascular disease (`29.0%`, *n* = 58).

2. **Strictly Non-Circular Exploratory Stratification (`src/clustering.py`)**
   - Clustering is restricted strictly to **18 non-redundant, log-transformed routine laboratory biomarkers** (excluding `Total_Cholesterol` due to `r = 0.965` collinearity with LDL).
   - **Age, illness duration, BMI, smoking, polypharmacy, comorbidities, and clinician-rated side-effect severity** are strictly held out as external clinical validators.
   - Includes full `k = 2–8` validation metrics, **100× column-permuted null silhouette baselines**, **500× bootstrap stability with Hungarian centroid alignment**, **Ward hierarchical cross-tabulation**, **continuous PCA ordination and loadings**, and **illness-duration stratified sensitivity analysis** (`≤5 y`, `6–15 y`, `>15 y`).

3. **Decomposed Metabolic & Pharmacological Indices (`src/ambi.py`)**
   - Replaces the conflated original composite with:
     - **Metabolic Dysregulation Score (MDS)**: Purely biological, equal-weighted formative cardiometabolic z-score (`0.25·z(BMI) + 0.25·z(log Glucose) + 0.25·z(log Triglycerides) - 0.25·z(HDL)`), eliminating HDL double-counting and treatment/comedication leakage.
     - **Antipsychotic Metabolic Load (AP-Load)**: Reports cumulative sum (`AP_Load_Sum`), mean, and maximum weights across active antipsychotics, plus explicit **Carbamazepine / CYP3A4 inducer** tracking.
     - **Revised Exploratory AMBI-r**: `0.50·z(MDS) + 0.50·z(AP_Load_Sum)` with leave-one-component-out (LOCO) sensitivity analysis.

4. **Covariate-Adjusted Case-Control & Multivariable Modeling (`src/stats.py`, `src/modeling.py`)**
   - Case-control comparisons report all available control covariates (smoking, diabetes, hypertension, CVD) plus **covariate-adjusted OLS** (age, sex, smoking, diabetes, hypertension) and **non-smoker/non-diabetic stratified sensitivity analyses**.
   - **Cross-sectional concurrent discrimination** (explicitly reframed from pre-treatment prediction) uses strictly fold-isolated imputation/standardization inside 5-fold stratified CV with **out-of-fold 50-repeat permutation importance** and sensitivity analyses excluding hepatic-code cases.
   - **Proportional-Odds Ordinal Logistic Regression** compares Model 1 (clinical/pharmacological + carbamazepine) vs. Model 2 (+ biological markers) via exact MLE, Likelihood-Ratio test, and a Brant-style proportional-odds assumption test.
   - **Exploratory Non-Overlapping Mediation** tests purely biological `MDS` as a mediator between `AP_Load_Sum` and side-effect severity (3,000 bootstraps) and reports the null result plainly.

## Quick Start

```bash
pip install -r requirements.txt
python3 run_pipeline.py
```

All tables are exported to `results/tables/`, publication figures (Figures 1–6, 300 DPI) to `results/figures/`, and summary diagnostics to `results/summary_metrics.json`.

## Repository Structure

```text
AlgerianSchizophreniaAnalysis/
├── data/
│   ├── patients_dataset.csv
│   ├── controls_dataset.csv
│   └── antipsychotic_ontology.json
├── src/
│   ├── data_loader.py
│   ├── ambi.py
│   ├── clustering.py
│   ├── stats.py
│   ├── modeling.py
│   └── visualization.py
├── results/
│   ├── figures/
│   ├── tables/
│   └── summary_metrics.json
├── run_pipeline.py
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT License (see `LICENSE`).


## Version 2.1 Methodological Sensitivity Suite (`src/advanced_sensitivity.py`)
- `table_s1_dimensional_pc_regression.csv`: Continuous PC1/PC2 latent-dimension regression against clinician-rated side-effect severity and CVD.
- `table_s2_adverse_effect_domains.csv`: Organ-domain disaggregation across six clinician-coded adverse-effect categories.
- `table_s3_threshold_firth_models.csv`: Threshold-specific 5-predictor parsimonious Firth-penalized cumulative logits (>=2, >=3, >=4) and within-patient BMI-adjusted Firth regression.
- `table_s4_normal_weight_evalues.csv`: Normal-weight patient restriction (BMI < 25 kg/m2) vs. controls and VanderWeele & Ding (2017) E-values.
