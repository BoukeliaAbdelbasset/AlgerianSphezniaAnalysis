"""
Pharmacological Ontology, Metabolic Dysregulation Score (MDS), & Revised AMBI-r
===============================================================================
Addresses Reviewer #1 (C4, C7, C9) and Reviewer #2 (M2, M5):
  1. Decomposes the conflated original AMBI into two orthogonal sub-scores:
     - Metabolic Dysregulation Score (MDS): purely biological, equal-weighted
       formative cardiometabolic z-score (weights sum to 1.00, no HDL double-counting,
       no treatment or comedication leakage).
     - Antipsychotic Metabolic Load (AP-Load): reports mean, cumulative sum
       (AP_Load_Sum, capturing polypharmacy burden), and maximum risk weight.
  2. Constructs a revised exploratory composite (AMBI-r = 0.50*z(MDS) + 0.50*z(AP_Load_Sum))
     excluding Metabolic-Comedication-Flag to prevent confounding by indication.
  3. Performs leave-one-component-out and alternative-weighting sensitivity analyses.
"""

import numpy as np
import pandas as pd
from scipy import stats


class AMBICalculator:
    """Computes pharmacological burden metrics, MDS, revised AMBI-r, and sensitivity analyses."""

    def __init__(self, ontology):
        self.ontology = ontology

    @staticmethod
    def _zscore(series):
        s = pd.Series(series, dtype=float)
        std = s.std(ddof=0)
        return (s - s.mean()) / (std if std > 0 else 1.0)

    @staticmethod
    def cronbach_alpha(matrix):
        """Compute Cronbach's alpha for diagnostic reporting of formative/reflective structure."""
        X = np.asarray(matrix, dtype=float)
        k = X.shape[1]
        if k < 2:
            return np.nan
        item_vars = np.var(X, axis=0, ddof=1)
        total_var = np.var(np.sum(X, axis=1), ddof=1)
        if total_var <= 0:
            return 0.0
        return float((k / (k - 1.0)) * (1.0 - np.sum(item_vars) / total_var))

    def compute_pharmacological_metrics(self, df_patients):
        """Map active medications to ontology classes, metabolic risk weights, and CYP3A4 flags."""
        ap_dict = self.ontology.get("antipsychotics", {})
        co_dict = self.ontology.get("comedications", {})
        tcols = [f"Treatment_{i}" for i in range(1, 7) if f"Treatment_{i}" in df_patients.columns]

        records = []
        for _, row in df_patients.iterrows():
            meds = [
                str(row[c]).strip()
                for c in tcols
                if pd.notnull(row[c]) and str(row[c]).strip().lower() not in ("", "nan", "0", "0.0")
            ]
            ap_weights = []
            ap_classes = set()
            has_met_comed = 0
            has_metformin = 0
            has_coaprovel = 0
            has_cbz = 0
            has_phenobarb = 0
            has_olanzapine = 0
            has_levomep = 0
            has_risperidone = 0
            has_aripiprazole = 0

            for m in meds:
                ml = m.lower()
                if "nozinan" in ml:
                    has_levomep = 1
                if "risperidon" in ml:
                    has_risperidone = 1
                if "olanzapine" in ml:
                    has_olanzapine = 1
                if "abilify" in ml:
                    has_aripiprazole = 1
                if "tegretol" in ml:
                    has_cbz = 1
                if "gardinal" in ml:
                    has_phenobarb = 1
                if "glucophage" in ml:
                    has_metformin = 1
                if "coaprovel" in ml:
                    has_coaprovel = 1

                for ap_key, ap_info in ap_dict.items():
                    if ap_key.lower() in ml or ml in ap_key.lower():
                        ap_weights.append(float(ap_info["metabolic_risk_weight"]))
                        cls = "Atypical" if "Atypical" in ap_info["class"] else "Typical"
                        ap_classes.add(cls)
                        break

                for co_key, co_info in co_dict.items():
                    if co_key.lower() in ml or ml in co_key.lower():
                        if co_info.get("is_metabolic_flag", False):
                            has_met_comed = 1
                        break

            if len(ap_classes) == 2:
                ap_regimen = "Mixed (Typical + Atypical)"
            elif "Atypical" in ap_classes:
                ap_regimen = "Atypical Only"
            elif "Typical" in ap_classes:
                ap_regimen = "Typical Only"
            else:
                ap_regimen = "None"

            records.append({
                "Polypharmacy_Count": len(meds),
                "AP_Count": len(ap_weights),
                "AP_Load_Mean": float(np.mean(ap_weights)) if ap_weights else 0.0,
                "AP_Load_Sum": float(np.sum(ap_weights)) if ap_weights else 0.0,
                "AP_Load_Max": float(np.max(ap_weights)) if ap_weights else 0.0,
                "AP_Class_Regimen": ap_regimen,
                "Metabolic_Comed_Flag": has_met_comed,
                "Metformin_Flag": has_metformin,
                "Antihypertensive_Flag": has_coaprovel,
                "Carbamazepine_Flag": has_cbz,
                "CYP3A4_Inducer_Flag": int(has_cbz or has_phenobarb),
                "Levomepromazine_Flag": has_levomep,
                "Risperidone_Flag": has_risperidone,
                "Olanzapine_Flag": has_olanzapine,
                "Aripiprazole_Flag": has_aripiprazole,
            })

        df_out = pd.concat([df_patients.reset_index(drop=True), pd.DataFrame(records)], axis=1)
        return df_out

    def compute_mds_and_ambi_revised(self, df_patients):
        """
        Compute:
          - MDS (purely biological, equal-weighted):
            MDS = 0.25*z(BMI) + 0.25*z(log1p Glucose) + 0.25*z(log1p Triglycerides) - 0.25*z(HDL)
          - AMBI_r (revised exploratory composite, weights sum to 1.00, no comedication leakage):
            AMBI_r = 0.50*z(MDS) + 0.50*z(AP_Load_Sum)
        Also returns diagnostic Cronbach's alpha and leave-one-component-out sensitivity.
        """
        df = df_patients.copy()
        if "AP_Load_Sum" not in df.columns:
            df = self.compute_pharmacological_metrics(df)

        z_bmi = self._zscore(df["BMI"])
        z_glu = self._zscore(np.log1p(df["Glucose"].clip(lower=0)))
        z_tg = self._zscore(np.log1p(df["Triglycerides"].clip(lower=0)))
        z_hdl_inv = -self._zscore(df["HDL"])
        z_ap_sum = self._zscore(df["AP_Load_Sum"])
        z_ap_mean = self._zscore(df["AP_Load_Mean"])

        df["MDS"] = 0.25 * z_bmi + 0.25 * z_glu + 0.25 * z_tg + 0.25 * z_hdl_inv
        df["AMBI_r"] = 0.50 * self._zscore(df["MDS"]) + 0.50 * z_ap_sum
        df["AMBI_r_meanAP"] = 0.50 * self._zscore(df["MDS"]) + 0.50 * z_ap_mean

        mds_alpha = self.cronbach_alpha(np.column_stack([z_bmi, z_glu, z_tg, z_hdl_inv]))
        ambi_alpha = self.cronbach_alpha(np.column_stack([z_bmi, z_glu, z_tg, z_hdl_inv, z_ap_sum]))

        # Leave-one-component-out sensitivity for MDS and AMBI_r
        components = {
            "BMI": z_bmi,
            "log_Glucose": z_glu,
            "log_Triglycerides": z_tg,
            "inv_HDL": z_hdl_inv,
            "AP_Load_Sum": z_ap_sum,
        }
        loco_rows = []
        for drop_name in components:
            kept = [v for k, v in components.items() if k != drop_name]
            loco_score = np.mean(kept, axis=0)
            r_ambi, p_ambi = stats.spearmanr(df["AMBI_r"], loco_score)
            r_se, p_se = stats.spearmanr(loco_score, df["Side_Effects_Severity"])
            loco_rows.append({
                "Dropped_Component": drop_name,
                "Spearman_r_with_Full_AMBI_r": float(r_ambi),
                "Spearman_r_with_Side_Effects": float(r_se),
                "P_Side_Effects": float(p_se),
            })

        # Also compare equal-weight 5-component mean vs 50/50 AMBI_r vs Mean-AP variant
        eq5 = np.mean(list(components.values()), axis=0)
        r_eq5, _ = stats.spearmanr(df["AMBI_r"], eq5)
        r_mean_ap, _ = stats.spearmanr(df["AMBI_r"], df["AMBI_r_meanAP"])

        diagnostics = {
            "mds_cronbach_alpha": round(mds_alpha, 3),
            "ambi_r_cronbach_alpha": round(ambi_alpha, 3),
            "spearman_ambi_r_vs_equal5": round(float(r_eq5), 3),
            "spearman_ambi_r_vs_meanAP": round(float(r_mean_ap), 3),
            "loco_sensitivity": pd.DataFrame(loco_rows),
        }
        return df, diagnostics
