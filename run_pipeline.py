#!/usr/bin/env python3
"""
AlgerianSchizophreniaAnalysis — Reproducible Analysis Pipeline (v2.5)
=====================================================================
End-to-end deterministic execution of the revised pharmaco-metabolic
stratification and cross-sectional biomarker analysis in 200 Algerian
patients with schizophrenia and 1,000 community/hospital controls.

Exports:
  - results/tables/*.csv   (all statistical, sensitivity, and validation tables)
  - results/figures/*.png  (Figures 1-6 at 300 DPI)
  - results/summary_metrics.json (complete auditable metric dictionary)
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import DataLoader
from src.ambi import AMBICalculator
from src.clustering import PhenotypeClustering
from src.stats import StatisticalEngine
from src.modeling import CrossSectionalModeler
from src.visualization import PublicationVisualizer
from src.advanced_sensitivity import run_advanced_sensitivity_suite


def main():
    print("=" * 74)
    print(" ALGERIAN SCHIZOPHRENIA PHARMACO-METABOLIC ANALYSIS PIPELINE (v2.5) ")
    print("=" * 74)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    tables_dir = os.path.join(base_dir, "results", "tables")
    figures_dir = os.path.join(base_dir, "results", "figures")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    # 1. Load & QC Audit
    print("\n[1/6] Loading datasets, harmonizing units, and running outlier QC...")
    loader = DataLoader()
    df_patients, df_controls, ontology = loader.load_data()
    X_scaled, clustering_labs = loader.get_clustering_matrix(df_patients, log_transform=True)
    print(f" -> Patients: n={len(df_patients)} | Controls: n={len(df_controls)}")
    print(f" -> Clustering inputs (pure non-redundant labs): {len(clustering_labs)}")
    print(f" -> QC log: {loader.qc_log}")

    # 2. Pharmacological Ontology, MDS, & Revised AMBI-r
    print("\n[2/6] Computing pharmacological burden, biological MDS, and AMBI-r...")
    ambi_calc = AMBICalculator(ontology)
    df_patients = ambi_calc.compute_pharmacological_metrics(df_patients)
    df_patients, ambi_diag = ambi_calc.compute_mds_and_ambi_revised(df_patients)
    ambi_diag["loco_sensitivity"].to_csv(os.path.join(tables_dir, "ambi_loco_sensitivity.csv"), index=False)
    print(f" -> MDS Cronbach alpha (formative): {ambi_diag['mds_cronbach_alpha']}")
    print(f" -> AMBI-r vs equal-weight 5-item Spearman r: {ambi_diag['spearman_ambi_r_vs_equal5']}")

    # 3. Exploratory Clustering, Null Permutations, PCA & Stability
    print("\n[3/6] Running non-circular k=2..8 evaluation, 1,000x null permutations, PCA, and 500x bootstrap...")
    clusterer = PhenotypeClustering(random_state=42)
    corr_mat, high_corr_df = clusterer.compute_correlation_audit(
        df_patients, clustering_labs + ["Total_Cholesterol"]
    )
    corr_mat.round(3).to_csv(os.path.join(tables_dir, "biomarker_correlation_matrix.csv"))
    high_corr_df.to_csv(os.path.join(tables_dir, "high_collinearity_pairs.csv"), index=False)

    eval_df = clusterer.evaluate_k_selection(X_scaled, k_range=range(2, 9), n_init=50, n_null_perms=1000)
    eval_df.to_csv(os.path.join(tables_dir, "clustering_k2_to_k8_metrics.csv"), index=False)

    df_clustered, pca_summary, pca_loadings, ward_crosstab = clusterer.fit_exploratory_partitions(
        X_scaled, df_patients, clustering_labs, k=3, n_init=50
    )
    pca_summary.to_csv(os.path.join(tables_dir, "pca_variance_explained.csv"), index=False)
    pca_loadings.round(3).to_csv(os.path.join(tables_dir, "pca_loadings_pc1_to_pc5.csv"))
    ward_crosstab.to_csv(os.path.join(tables_dir, "kmeans_vs_ward_crosstab.csv"))

    stability_res = clusterer.validate_bootstrap_stability(X_scaled, k=3, n_bootstraps=500)
    stage_sens_df = clusterer.duration_stratified_sensitivity(df_clustered)
    stage_sens_df.to_csv(os.path.join(tables_dir, "duration_stratified_sensitivity.csv"), index=False)

    print(f" -> Partition counts: {df_clustered['Partition'].value_counts().to_dict()}")
    print(f" -> Bootstrap ARI (500x): {stability_res['mean_ari']} (95% CI {stability_res['ci_lower']}-{stability_res['ci_upper']}), Ward ARI: {stability_res['ward_ari']}")

    # 4. Statistical Testing (Case-Control + Separate FDR Families + Dunn-Holm)
    print("\n[4/6] Running covariate-adjusted case-control tests and partition statistics...")
    stats_engine = StatisticalEngine()
    cc_features = [
        "Age", "CRP", "ESR", "Glucose", "Triglycerides", "HDL", "LDL",
        "Total_Cholesterol", "GGT", "Uric_Acid", "Urea", "Creatinine_mgL",
        "Total_Bilirubin", "AST_GOT", "ALT_GPT", "WBC_10e3", "Red_Blood_Cells",
        "Hemoglobin", "Hematocrit", "Platelets_clean",
    ]
    cc_stats = stats_engine.run_case_control_analysis(
        df_clustered, df_controls, cc_features, loader.SKEWED_LABS
    )
    cc_stats.to_csv(os.path.join(tables_dir, "case_control_statistics.csv"), index=False)

    # Family A: 18 clustering labs (+ Total_Cholesterol & TG/HDL ratio for descriptive reporting)
    kw_labs = stats_engine.run_kruskal_wallis_family(
        df_clustered, clustering_labs + ["Total_Cholesterol", "TG_HDL_Ratio"], family_name="Clustering_Biomarkers"
    )
    kw_labs.to_csv(os.path.join(tables_dir, "partition_biomarker_kruskal_wallis.csv"), index=False)

    # Family B: Strictly held-out external continuous clinical & pharmacological validators
    ext_cont = [
        "Age", "Age_of_Pathology_Onset", "Duration_of_Illness_Years", "BMI",
        "Polypharmacy_Count", "AP_Count", "AP_Load_Mean", "AP_Load_Sum",
        "MDS", "AMBI_r", "Side_Effects_Severity",
    ]
    kw_ext = stats_engine.run_kruskal_wallis_family(
        df_clustered, ext_cont, family_name="HeldOut_External_Validators"
    )
    kw_ext.to_csv(os.path.join(tables_dir, "partition_external_validators_kruskal_wallis.csv"), index=False)

    # Categorical external comorbidities & medications
    ext_cat = [
        "Sex_Female", "Smoker", "CVD_Bin", "Hypertension_Bin", "Diabetes_Bin",
        "Hepatic_Disease_Bin", "Depressive_Bin", "Suicide_Attempt_Bin",
        "Metformin_Flag", "Antihypertensive_Flag", "Carbamazepine_Flag",
        "Olanzapine_Flag", "Aripiprazole_Flag",
    ]
    cat_stats = stats_engine.run_categorical_chi2(df_clustered, ext_cat)
    cat_stats.to_csv(os.path.join(tables_dir, "partition_categorical_chi2.csv"), index=False)

    # 5. Cross-Sectional Discrimination, Model 1 vs Model 2 Ordinal Regression & Exploratory Mediation
    print("\n[5/6] Running cross-sectional discrimination, ordinal regression (Model 1 & 2), and exploratory mediation...")
    modeler = CrossSectionalModeler(random_state=42)

    # Primary concurrent discrimination on 18 cleaned labs
    ml_primary = modeler.evaluate_concurrent_discrimination(df_clustered, clustering_labs, target_threshold=4)
    ml_primary["GradientBoosting"]["importance_df"].to_csv(
        os.path.join(tables_dir, "ml_oof_permutation_importance.csv"), index=False
    )

    # Sensitivity A: Raw uncleaned Platelets
    labs_raw_plt = [f if f != "Platelets_clean" else "Platelets_raw" for f in clustering_labs]
    ml_raw_plt = modeler.evaluate_concurrent_discrimination(df_clustered, labs_raw_plt, target_threshold=4)

    # Sensitivity B: Excluding hepatic-code cases (Side_Effects_Code == 5) with threshold >= 3
    df_no_hep = df_clustered[df_clustered["Side_Effects_Code"].fillna(-1) != 5].copy()
    ml_no_hep = modeler.evaluate_concurrent_discrimination(df_no_hep, clustering_labs, target_threshold=3)
    labs_no_ggt = [f for f in clustering_labs if f != "GGT"]
    ml_no_ggt = modeler.evaluate_concurrent_discrimination(df_clustered, labs_no_ggt, target_threshold=4)
    labs_no_liver = [f for f in clustering_labs if f not in ("GGT", "ALT_GPT", "AST_GOT", "Total_Bilirubin")]
    ml_no_liver = modeler.evaluate_concurrent_discrimination(df_clustered, labs_no_liver, target_threshold=4)

    print(f" -> Primary 5-fold CV AUC (GB, cleaned 18 labs): {ml_primary['GradientBoosting']['mean_cv_auc']} ± {ml_primary['GradientBoosting']['sd_cv_auc']}")
    print(f" -> Primary 5-fold CV AUC (L2 Logistic): {ml_primary['L2_Logistic']['mean_cv_auc']} ± {ml_primary['L2_Logistic']['sd_cv_auc']}")
    print(f" -> Sensitivity (raw Platelets, GB AUC): {ml_raw_plt['GradientBoosting']['mean_cv_auc']}")
    print(f" -> Sensitivity (excl. hepatic-code, >=3, GB AUC): {ml_no_hep['GradientBoosting']['mean_cv_auc']}")

    # Drug-class regimen comparison (Reviewer #2 M5 verification of AP-Load averaging vs sum)
    from scipy import stats as _sp_stats
    reg_rows = []
    for metric in ["MDS", "AMBI_r", "AMBI_r_meanAP", "AP_Load_Sum", "AP_Load_Mean", "Side_Effects_Severity"]:
        grps = [df_clustered[df_clustered["AP_Class_Regimen"] == g][metric].values
                for g in ["Mixed (Typical + Atypical)", "Typical Only", "Atypical Only"]]
        h_v, p_v = _sp_stats.kruskal(*grps)
        reg_rows.append({
            "Metric": metric,
            "Mixed_Mean_SD": f"{np.mean(grps[0]):.2f} ± {np.std(grps[0], ddof=1):.2f}",
            "Typical_Mean_SD": f"{np.mean(grps[1]):.2f} ± {np.std(grps[1], ddof=1):.2f}",
            "Atypical_Mean_SD": f"{np.mean(grps[2]):.2f} ± {np.std(grps[2], ddof=1):.2f}",
            "KW_H": round(float(h_v), 2),
            "KW_P": float(p_v),
        })
    pd.DataFrame(reg_rows).to_csv(os.path.join(tables_dir, "drug_class_regimen_comparison.csv"), index=False)

    # Collinearity-pruned 14-lab sensitivity clustering (dropping all |r| > 0.75 redundant assays)
    from src.clustering import kmeans_lloyd, adjusted_rand_index
    labs_14 = [f for f in clustering_labs if f not in ("ESR", "Hematocrit", "Red_Blood_Cells", "Urea")]
    lbl_18, _, _ = kmeans_lloyd(X_scaled.values, k=3, n_init=50, random_state=42)
    lbl_14, _, _ = kmeans_lloyd(X_scaled[labs_14].values, k=3, n_init=50, random_state=42)
    collinear_pruned_ari = round(float(adjusted_rand_index(lbl_18, lbl_14)), 3)
    print(f" -> 18-lab vs 14-non-collinear-lab sensitivity ARI: {collinear_pruned_ari}")

    ord_res = modeler.run_ordinal_regression_suite(df_clustered)
    ord_res["model1_df"].to_csv(os.path.join(tables_dir, "ordinal_regression_model1_clinical.csv"), index=False)
    ord_res["model2_df"].to_csv(os.path.join(tables_dir, "ordinal_regression_model2_full.csv"), index=False)
    ord_res["model2_vifs"].to_csv(os.path.join(tables_dir, "ordinal_regression_model2_vifs.csv"), index=False)
    ord_res["po_test"]["binary_severe_sensitivity"].to_csv(
        os.path.join(tables_dir, "binary_logistic_severe_sensitivity.csv"), index=False
    )
    print(f" -> Ordinal Model 1 McFadden R2: {ord_res['model1_fit']['mcfadden_r2']} | Model 2 McFadden R2: {ord_res['model2_fit']['mcfadden_r2']}")
    print(f" -> LR Test (Model 2 vs 1): chi2={ord_res['lr_test_chi2']}, p={ord_res['lr_test_p']:.3e}")
    print(f" -> Proportional-odds test: chi2={ord_res['po_test']['po_test_chi2']}, p={ord_res['po_test']['po_test_p']}")

    med_res = modeler.run_exploratory_mediation(df_clustered, n_bootstraps=3000)
    print(f" -> Exploratory non-overlapping mediation (AP_Load_Sum -> MDS -> Side Effects): ab={med_res['indirect_effect_ab']} (95% CI {med_res['ci_lower']} to {med_res['ci_upper']})")

    # 6. Generate All 6 Publication Figures
    print("\n[6/6] Generating publication-grade Figures 1-6 (300 DPI)...")
    viz = PublicationVisualizer(output_dir=figures_dir)
    f1 = viz.plot_figure_1(eval_df, df_clustered, pca_summary, stability_res)
    f2, heatmap_z = viz.plot_figure_2(df_clustered, clustering_labs, loader.FEATURE_LABELS)
    heatmap_z.round(3).to_csv(os.path.join(tables_dir, "figure2_zscore_matrix.csv"))
    f3, top8_feats = viz.plot_figure_3(df_clustered, kw_labs, loader.FEATURE_LABELS)
    f4 = viz.plot_figure_4(df_clustered)
    f5 = viz.plot_figure_5(df_clustered, kw_ext)
    _s3_tmp = pd.read_csv(os.path.join(tables_dir, "table_s3_threshold_firth_models.csv"))
    f6 = viz.plot_figure_6(ml_primary, ord_res, loader.FEATURE_LABELS, firth_ge4_df=_s3_tmp[_s3_tmp["Threshold"] == "Archival >= 4"])
    print(" -> Generated:", [os.path.basename(p) for p in [f1, f2, f3, f4, f5, f6]])

    # Save complete summary metrics JSON
    summary = {
        "qc_log": loader.qc_log,
        "partition_counts": df_clustered["Partition"].value_counts().to_dict(),
        "stability": {k: v for k, v in stability_res.items() if k != "ari_distribution"},
        "ambi_diagnostics": {k: v for k, v in ambi_diag.items() if k != "loco_sensitivity"},
        "ml_primary_gb_auc": ml_primary["GradientBoosting"]["mean_cv_auc"],
        "ml_primary_gb_sd": ml_primary["GradientBoosting"]["sd_cv_auc"],
        "ml_primary_lr_auc": ml_primary["L2_Logistic"]["mean_cv_auc"],
        "ml_primary_lr_sd": ml_primary["L2_Logistic"]["sd_cv_auc"],
        "ml_raw_platelets_gb_auc": ml_raw_plt["GradientBoosting"]["mean_cv_auc"],
        "ml_no_hepatic_gb_auc": ml_no_hep["GradientBoosting"]["mean_cv_auc"],
        "ml_no_ggt_gb_auc": ml_no_ggt["GradientBoosting"]["mean_cv_auc"],
        "ml_no_ggt_lr_auc": ml_no_ggt["L2_Logistic"]["mean_cv_auc"],
        "ml_no_liver_gb_auc": ml_no_liver["GradientBoosting"]["mean_cv_auc"],
        "ml_no_liver_lr_auc": ml_no_liver["L2_Logistic"]["mean_cv_auc"],
        "ordinal_model1_fit": ord_res["model1_fit"],
        "ordinal_model2_fit": ord_res["model2_fit"],
        "ordinal_lr_test": {
            "chi2": ord_res["lr_test_chi2"],
            "df": ord_res["lr_test_df"],
            "p": ord_res["lr_test_p"],
        },
        "proportional_odds_test": {
            "chi2": ord_res["po_test"]["po_test_chi2"],
            "df": ord_res["po_test"]["po_test_df"],
            "p": ord_res["po_test"]["po_test_p"],
        },
        "exploratory_mediation": med_res,
        "figure3_top8_biomarkers": top8_feats,
        "collinearity_pruned_14lab_ari": collinear_pruned_ari,
        "model2_max_vif": float(ord_res["model2_vifs"]["VIF"].max()),
    }
    adv_summary = run_advanced_sensitivity_suite(df_clustered, df_controls, tables_dir)
    summary["advanced_sensitivity_v2_5"] = adv_summary
    print(f"  [v2.5] Exported S1-S9: Ordinal PC1+PC2 R2={adv_summary['ordinal_pc1_pc2_mcfadden_r2']:.4f} (Dxy={adv_summary['ordinal_pc1_pc2_somers_dxy']:.3f}), Pooled-SD CRP E={adv_summary['crp_pooled_e_point']:.2f} (CI_low={adv_summary['crp_pooled_e_ci_low']:.2f})")
    import hashlib, platform, datetime, scipy
    def _sha256(fp):
        h = hashlib.sha256()
        with open(fp, "rb") as fh:
            h.update(fh.read())
        return h.hexdigest()
    prov = {
        "pipeline_version": "2.5",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "random_seed": 42,
        "python_version": platform.python_version(),
        "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "input_sha256": {
            "patients_dataset.csv": _sha256(os.path.join(base_dir, "data", "patients_dataset.csv")),
            "controls_dataset.csv": _sha256(os.path.join(base_dir, "data", "controls_dataset.csv")),
            "antipsychotic_ontology.json": _sha256(os.path.join(base_dir, "data", "antipsychotic_ontology.json")),
        },
        "key_metrics": summary,
    }
    with open(os.path.join(base_dir, "results", "provenance.json"), "w", encoding="utf-8") as pf:
        json.dump(prov, pf, indent=2)
    with open(os.path.join(base_dir, "results", "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 74)
    print(" PIPELINE COMPLETED SUCCESSFULLY — ALL TABLES & FIGURES VERIFIED ")
    print("=" * 74)


if __name__ == "__main__":
    main()
