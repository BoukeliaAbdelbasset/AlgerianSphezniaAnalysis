#!/usr/bin/env python3
"""
SphezniaAnalysis Pipeline Orchestrator
=======================================
Master CLI script for end-to-end execution of schizophrenia pharmaco-metabolic phenotyping analysis.
Generates all publication figures (Figures 1-5) and summary statistical tables.

Author: Abdelbasset BOUKLIA (Code Editor & Lead Developer), Atika SADOKI, Feriel SELLAM, Khadija BESSEDIK, Besma BEL HADJ JRAD (2026)
"""

import sys
import os
import pandas as pd

# Add local src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.clustering import PhenotypeClustering
from src.stats import StatisticalEngine
from src.ambi import AMBICalculator
from src.modeling import PredictiveModeler
from src.visualization import PublicationVisualizer


def main():
    print("=" * 70)
    print(" SPHEZNIA ANALYSIS: PHARMACO-METABOLIC PHENOTYPING IN SCHIZOPHRENIA ")
    print("=" * 70)

    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    tables_dir = os.path.join(base_dir, 'results', 'tables')
    figures_dir = os.path.join(base_dir, 'results', 'figures')
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # 1. Load Data
    print("\n[1/6] Loading datasets and pharmacological ontology...")
    loader = DataLoader()
    df_patients, df_controls, ontology = loader.load_data()
    X_scaled, features = loader.get_standardized_features()
    print(f" -> Patients: {len(df_patients)}, Controls: {len(df_controls)}")
    print(f" -> Core clinical features standardized: {len(features)}")

    # 2. AMBI & Pharmacological Burden Calculation
    print("\n[2/6] Calculating AP-Load and AMBI composite scores...")
    ambi_calc = AMBICalculator(ontology)
    df_patients = ambi_calc.compute_ap_load(df_patients)
    df_patients = ambi_calc.calculate_ambi_score(df_patients)
    print(f" -> AMBI scores calculated (Mean: {df_patients['AMBI_Score'].mean():.3f}, SD: {df_patients['AMBI_Score'].std():.3f})")

    # 3. Phenotype Clustering & Stability Analysis
    print("\n[3/6] Running K-means clustering (k=2..8) and bootstrap stability analysis...")
    clusterer = PhenotypeClustering(random_state=42)
    eval_df = clusterer.evaluate_k_selection(X_scaled)
    df_clustered, kmeans_model = clusterer.fit_optimal_clusters(X_scaled, df_patients, k=3)
    stability_res = clusterer.validate_stability(X_scaled, n_bootstraps=500, k=3)

    print(f" -> Optimal k=3 chosen.")
    print(f" -> Phenotype breakdown: {dict(df_clustered['Cluster'].value_counts())}")
    print(f" -> Bootstrap ARI (500 iterations): {stability_res['mean_bootstrap_ari']:.2f} (95% CI: {stability_res['ci_lower']:.2f}–{stability_res['ci_upper']:.2f})")
    print(f" -> Ward Hierarchical Agreement: ARI = {stability_res['ward_ari']:.2f}")

    # 4. Statistical Testing & FDR Correction
    print("\n[4/6] Running non-parametric Kruskal-Wallis tests and FDR corrections...")
    stats_engine = StatisticalEngine()

    # Case-Control comparison
    cc_stats = stats_engine.run_case_control_stats(df_patients, df_controls, features)
    cc_stats.to_csv(os.path.join(tables_dir, 'case_control_statistics.csv'), index=False)

    # Phenotype comparison (Kruskal-Wallis)
    kw_stats = stats_engine.run_kruskal_wallis_phenotypes(df_clustered, group_col='Cluster', features=features)
    kw_stats.to_csv(os.path.join(tables_dir, 'phenotype_kruskal_wallis_stats.csv'), index=False)

    # Categorical comorbidity comparisons
    cat_stats = stats_engine.run_categorical_chi2(df_clustered, group_col='Cluster')
    cat_stats.to_csv(os.path.join(tables_dir, 'categorical_comorbidity_stats.csv'), index=False)

    print(f" -> Case-Control & Phenotype Kruskal-Wallis summary tables exported.")

    # 5. Predictive Modeling
    print("\n[5/6] Training Gradient Boosting classifier and fitting ordinal logistic regression...")
    modeler = PredictiveModeler(random_state=42)

    # ML Classifier (5-fold CV AUC)
    lab_features = loader.LAB_MARKERS_ONLY
    ml_cv_results = modeler.train_side_effect_classifier(df_clustered, features=lab_features)
    print(f" -> Gradient Boosting 5-Fold CV AUC: {ml_cv_results['mean_auc']:.2f} ± {ml_cv_results['std_auc']:.2f}")

    # Ordinal Regression
    ord_reg_df = modeler.run_ordinal_logistic_regression(df_clustered)
    ord_reg_df.to_csv(os.path.join(tables_dir, 'ordinal_logistic_regression.csv'), index=False)

    # Baron-Kenny Mediation Model
    mediation_res = modeler.run_bootstrap_mediation(df_clustered, n_bootstraps=3000)
    print(f" -> AMBI Bootstrap Mediation Indirect Effect: {mediation_res['indirect_effect']:.3f} (95% CI: {mediation_res['ci_lower']:.3f} to {mediation_res['ci_upper']:.3f})")

    # 6. Generate Publication Figures
    print("\n[6/6] Generating high-resolution publication figure panels (Figures 1-5)...")
    viz = PublicationVisualizer(output_dir=figures_dir)

    fig1_path = viz.plot_figure_1(eval_df, df_clustered, stability_res)
    print(f" -> Saved Figure 1: {fig1_path}")

    fig2_path = viz.plot_figure_2(df_clustered, features)
    print(f" -> Saved Figure 2: {fig2_path}")

    fig3_path = viz.plot_figure_3(df_clustered, kw_stats)
    print(f" -> Saved Figure 3: {fig3_path}")

    fig4_path = viz.plot_figure_4(df_clustered)
    print(f" -> Saved Figure 4: {fig4_path}")

    fig5_path = viz.plot_figure_5(df_clustered, ml_cv_results, ord_reg_df)
    print(f" -> Saved Figure 5: {fig5_path}")

    print("\n" + "=" * 70)
    print(" ANALYSIS PIPELINE COMPLETED SUCCESSFULLY! ")
    print(" Results saved in directory: 'results/' ")
    print("=" * 70)


if __name__ == "__main__":
    main()
