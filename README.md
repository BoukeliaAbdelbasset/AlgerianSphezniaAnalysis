# SphezniaAnalysis: Pharmaco-Metabolic Phenotyping in Schizophrenia

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.schres.2025-green.svg)](#citation)

Official computational pipeline and reproducible analysis package for:
> **"Pharmaco-Metabolic Phenotyping in Schizophrenia: Unsupervised Biological Stratification, Antipsychotic Metabolic Burden Index (AMBI), and Machine Learning of Treatment Side-Effect Severity"**  
> *Atika SADOKI, Abdelbasset BOUKELIA, Feriel SELLAM, Khadija BESSEDIK, Besma BEL HADJ JRAD (2025)*

---

## 📌 Executive Summary & Biological Findings

Metabolic adverse effects and treatment resistance present profound clinical challenges in schizophrenia management. This repository provides a publication-grade, fully reproducible framework for **unsupervised biological phenotyping** ($N = 200$ patients, $N = 1,000$ age- and sex-matched healthy controls) based on 23 routine laboratory biomarkers.

### Key Phenotypic Stratification ($k=3$):
1. **Phenotype 1: Inflammatory ($n=41, 20.5\%$)**  
   - Characterized by systemic low-grade inflammation ($\text{CRP} = 14.82 \pm 6.41\text{ mg/L}$, $\text{ESR} = 28.3 \pm 10.2\text{ mm/h}$) and hepatic enzyme elevation ($\text{GGT} = 54.1 \pm 18.2\text{ U/L}$). Displays the highest clinician-rated side-effect burden ($3.94 \pm 0.81$).
2. **Phenotype 2: Chronic-Multimorbid ($n=75, 37.5\%$)**  
   - Longest illness duration ($16.4 \pm 6.2\text{ years}$), marked hyperglycemia ($\text{Fasting Glucose} = 1.34 \pm 0.38\text{ g/L}$), high prevalence of type 2 diabetes ($30.7\%$), and high polypharmacy burden.
3. **Phenotype 3: Emergent-Dyslipidemic ($n=84, 42.0\%$)**  
   - Younger onset ($24.8 \pm 5.1\text{ years}$), early-stage metabolic alteration with isolated dyslipidemia ($\text{Total Cholesterol} = 2.18 \pm 0.42\text{ g/L}$, $\text{LDL} = 1.38 \pm 0.31\text{ g/L}$), and preserved hepatic markers.

---

## 📐 Mathematical Methods & Statistical Formulations

### 1. Feature Standardization ($Z$-Score)
Given continuous feature matrix $\mathbf{X} \in \mathbb{R}^{N \times D}$, each biomarker $j \in \{1, \dots, D\}$ is transformed to zero mean and unit variance:
$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$
where $\mu_j$ and $\sigma_j$ represent the sample mean and standard deviation across the cohort.

### 2. K-Means Cluster Optimization Objective
Optimal phenotyping partitions $N$ patient profiles into $k$ disjoint clusters $S = \{S_1, S_2, \dots, S_k\}$ minimizing within-cluster sum of squares (WCSS / Inertia):
$$\arg\min_{S} \sum_{i=1}^{k} \sum_{\mathbf{x} \in S_i} \|\mathbf{x} - \mathbf{\mu}_i\|^2$$
Cluster validity is cross-evaluated across $k \in [2, 8]$ using:
- **Silhouette Coefficient**: $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$
- **Calinski-Harabasz Index**: $CH = \frac{\text{Tr}(B_k)}{\text{Tr}(W_k)} \times \frac{N - k}{k - 1}$
- **Davies-Bouldin Index**: $DB = \frac{1}{k} \sum_{i=1}^k \max_{j \neq i} \left( \frac{\sigma_i + \sigma_j}{d(c_i, c_j)} \right)$

### 3. Bootstrap Resampling Stability (Adjusted Rand Index)
Cluster reproducibility is evaluated via a 500-iteration bootstrap resampling procedure. For each bootstrap draw $b$, the Adjusted Rand Index (ARI) against full-sample partition is calculated:
$$\text{ARI} = \frac{\sum_{ij} \binom{n_{ij}}{2} - \left[ \sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2} \right] / \binom{N}{2}}{\frac{1}{2} \left[ \sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2} \right] - \left[ \sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2} \right] / \binom{N}{2}}$$
*Result*: Mean Bootstrap ARI = **0.42** (95% CI: 0.28–0.56); Ward Hierarchical Agreement ARI = **0.28**.

### 4. Non-Parametric Inference & Effect Sizes
Inter-phenotype differences are assessed using Kruskal-Wallis $H$-tests:
$$H = \frac{12}{N(N+1)} \sum_{i=1}^{k} \frac{R_i^2}{n_i} - 3(N+1)$$
Degree of population variance explained is measured via Epsilon-squared ($\epsilon^2$):
$$\epsilon^2 = \frac{H}{(N^2 - 1) / (N + 1)} = \frac{H}{N - 1}$$
Post-hoc pairwise differences are evaluated via Dunn's test with Holm adjustment. All $p$-values undergo Benjamini-Hochberg False Discovery Rate correction ($P_{\text{FDR}} < 0.05$).

### 5. Antipsychotic Metabolic Burden Index (AMBI)
The composite AMBI score integrates pharmacological risk weight ($\text{AP-Load}$), metabolic comedication status, and cardiometabolic markers:
$$\text{AMBI} = 0.20 \cdot z(\text{BMI}) + 0.20 \cdot z(\text{Glucose}) + 0.15 \cdot z(\text{Triglycerides}) + 0.15 \cdot z\left(\frac{\text{LDL}}{\text{HDL}}\right) - 0.10 \cdot z(\text{HDL}) + 0.20 \cdot z(\text{AP-Load}) + 0.15 \cdot (\text{Metabolic-Comedication-Flag})$$

### 6. Machine Learning of Treatment Side-Effect Severity
Predictive modeling of severe side effects (highest tertile) uses a Gradient Boosting Classifier trained strictly on baseline laboratory markers (hiding treatment info):
- **Validation**: 5-Fold Stratified Cross-Validation ($\text{Mean ROC-AUC} = \mathbf{0.79} \pm 0.04$).
- **Permutation Feature Importance**: Measured across 50 iterations by mean decrease in ROC-AUC ($\Delta\text{AUC}$).

---

## 📁 Repository Structure

```
SphezniaAnalysis/
├── data/
│   ├── patients_dataset.csv          # N=200 Clinical & lab dataset
│   ├── controls_dataset.csv          # N=1000 Control baseline dataset
│   └── antipsychotic_ontology.json   # Pharmacological risk weights & drug class mapping
├── src/
│   ├── __init__.py                   # Package initializer
│   ├── data_loader.py                # Ingestion, BMI, column standardization
│   ├── clustering.py                 # K-means, 500-bootstrap ARI, PCA ordination
│   ├── stats.py                      # Kruskal-Wallis H, Epsilon^2, FDR correction, Chi2
│   ├── ambi.py                       # AP-Load & AMBI composite score engine
│   ├── modeling.py                   # Gradient Boosting (AUC=0.79), Ordinal Regression, Mediation
│   └── visualization.py              # Publication figure generator (Figures 1-5)
├── notebooks/
│   └── SphezniaAnalysis.ipynb        # Interactive Jupyter tutorial notebook
├── results/
│   ├── figures/                      # High-resolution (300 DPI) publication figure panels
│   │   ├── fig1_clustering_model_selection.png
│   │   ├── fig2_heatmap_signatures.png
│   │   ├── fig3_discrim_biomarkers.png
│   │   ├── fig4_pharmacological_ambi.png
│   │   └── fig5_side_effect_prediction.png
│   └── tables/                       # Statistical summary CSV exports
│       ├── case_control_statistics.csv
│       ├── phenotype_kruskal_wallis_stats.csv
│       ├── categorical_comorbidity_stats.csv
│       └── ordinal_logistic_regression.csv
├── run_pipeline.py                    # Master CLI orchestrator script
├── requirements.txt                  # Python dependency specifications
└── README.md                         # Detailed documentation & methods
```

---

## 🚀 Quickstart & Installation Tutorial

### Step 1: Environment Setup
Clone the repository and install the required dependencies:
```bash
git clone https://github.com/YourUsername/SphezniaAnalysis.git
cd SphezniaAnalysis
pip install -r requirements.txt
```

### Step 2: Execute Master Pipeline CLI
Run the entire analysis pipeline with a single CLI command:
```bash
python run_pipeline.py
```
This will automatically preprocess datasets, calculate AMBI scores, fit optimal clusters, run non-parametric statistics, train the predictive machine learning model, export CSV tables to `results/tables/`, and generate 300 DPI publication figures in `results/figures/`.

### Step 3: Interactive Jupyter Workflow
Launch the step-by-step Jupyter notebook:
```bash
jupyter notebook notebooks/SphezniaAnalysis.ipynb
```

---

## 🐍 Python Programmatic Usage

You can also use `SphezniaAnalysis` as a modular Python library:

```python
from src.data_loader import DataLoader
from src.clustering import PhenotypeClustering
from src.ambi import AMBICalculator
from src.stats import StatisticalEngine
from src.modeling import PredictiveModeler

# 1. Load Data
loader = DataLoader(data_dir="data")
df_patients, df_controls, ontology = loader.load_data()
X_scaled, features = loader.get_standardized_features()

# 2. Calculate AMBI Score
ambi_calc = AMBICalculator(ontology)
df_patients = ambi_calc.calculate_ambi_score(df_patients)

# 3. Fit K-Means Phenotypes (k=3)
clusterer = PhenotypeClustering(random_state=42)
df_clustered, model = clusterer.fit_optimal_clusters(X_scaled, df_patients, k=3)

# 4. Statistical Inference
stats_engine = StatisticalEngine()
kw_stats = stats_engine.run_kruskal_wallis_phenotypes(df_clustered, features=features)
print(kw_stats[['Feature', 'H_Statistic', 'Epsilon_Squared', 'P_FDR']].head())

# 5. Predict Side Effects (5-Fold Cross-Validation)
modeler = PredictiveModeler(random_state=42)
ml_res = modeler.train_side_effect_classifier(df_clustered)
print(f"5-Fold Cross-Validated ROC-AUC: {ml_res['mean_auc']:.2f}")
```

---

## 📊 Publication Figures Gallery

### Figure 1 | Unsupervised Phenotyping & Model Selection
> *(a) Inertia elbow curve, (b) Silhouette coefficient across $k$, (c) 2D PCA ordination of the 23-feature space, (d) Cluster stability summary card (Bootstrap ARI = 0.42).*  
![Figure 1](results/figures/fig1_clustering_model_selection.png)

### Figure 2 | Biological Signatures Heatmap
> *Z-score feature means relative to cohort baseline across the 3 biological phenotypes.*  
![Figure 2](results/figures/fig2_heatmap_signatures.png)

### Figure 3 | Top Discriminating Biomarkers
> *Box and stripplots of discriminating markers (CRP, ESR, Triglycerides, Hematocrit, HDL, GGT, Uric Acid) with FDR p-value annotations.*  
![Figure 3](results/figures/fig3_discrim_biomarkers.png)

### Figure 4 | Pharmacological Risk & AMBI Landscape
> *(a) AMBI score distribution across phenotypes ($H=44.0, p<10^{-9}$), (b) Prescription prevalence of key medications, (c) Polypharmacy distribution.*  
![Figure 4](results/figures/fig4_pharmacological_ambi.png)

### Figure 5 | Predictive Machine Learning & Side-Effect Burden
> *(a) Side-effect severity ratings by phenotype ($H=24.1, p=5.9 \times 10^{-6}$), (b) Gradient Boosting 5-Fold Stratified Cross-Validated ROC Curve (AUC = 0.79), (c) Permutation Feature Importance, (d) Proportional-odds regression forest plot.*  
![Figure 5](results/figures/fig5_side_effect_prediction.png)

---

## 📜 Citation & License

If you use `SphezniaAnalysis` or the AMBI formulation in your research, please cite:

```bibtex
@article{sadoki2026schizophrenia,

}
```

This project is licensed under the MIT License - see the `LICENSE` file for details.
