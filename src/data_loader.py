"""
Data Loader & Quality-Control Audit Module
==========================================
Loads raw patient (n=200) and control (n=1,000) datasets, performs explicit
laboratory unit harmonization and physiologically impossible outlier auditing,
and strictly separates the 18 non-redundant biological clustering inputs from
held-out external clinical, demographic, and pharmacological validators.
"""

import os
import json
import numpy as np
import pandas as pd


class DataLoader:
    """Data loading, unit harmonization, outlier QC, and feature preparation."""

    # 18 non-redundant routine laboratory biomarkers used EXCLUSIVELY for clustering.
    # Total_Cholesterol is excluded from clustering due to collinearity with LDL (r = 0.965).
    # Age, Duration_of_Illness_Years, BMI, Smoking_Status, Polypharmacy, Comorbidities,
    # and Side_Effects_Severity are STRICTLY HELD OUT as external validators.
    CLUSTERING_18_LABS = [
        "CRP",
        "ESR",
        "Glucose",
        "Triglycerides",
        "HDL",
        "LDL",
        "GGT",
        "Uric_Acid",
        "WBC_10e3",
        "Red_Blood_Cells",
        "Hemoglobin",
        "Hematocrit",
        "Platelets_clean",
        "AST_GOT",
        "ALT_GPT",
        "Urea",
        "Creatinine_mgL",
        "Total_Bilirubin",
    ]

    # Right-skewed biomarkers log1p-transformed prior to standardization
    SKEWED_LABS = [
        "CRP",
        "ESR",
        "GGT",
        "Triglycerides",
        "Glucose",
        "Urea",
        "Creatinine_mgL",
        "AST_GOT",
        "ALT_GPT",
    ]

    # Human-readable labels with verified clinical units
    FEATURE_LABELS = {
        "CRP": "CRP (mg/L)",
        "ESR": "ESR (mm/h)",
        "Glucose": "Fasting glucose (mg/dL)",
        "Triglycerides": "Triglycerides (mg/dL)",
        "HDL": "HDL cholesterol (mg/dL)",
        "LDL": "LDL cholesterol (mg/dL)",
        "Total_Cholesterol": "Total cholesterol (mg/dL)",
        "TG_HDL_Ratio": "TG/HDL ratio",
        "GGT": "GGT (U/L)",
        "Uric_Acid": "Uric acid (mg/L)",
        "WBC_10e3": "WBC (×10³/µL)",
        "Red_Blood_Cells": "RBC (×10⁶/µL)",
        "Hemoglobin": "Hemoglobin (g/L)",
        "Hematocrit": "Hematocrit (%)",
        "Platelets_clean": "Platelets (×10³/µL)",
        "AST_GOT": "AST/GOT (U/L)",
        "ALT_GPT": "ALT/GPT (U/L)",
        "Urea": "Urea (mg/dL)",
        "Creatinine_mgL": "Creatinine (mg/L)",
        "Total_Bilirubin": "Total bilirubin (mg/L)",
    }

    def __init__(self, data_dir=None):
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.data_dir = os.path.join(base_dir, "data")
        else:
            self.data_dir = data_dir

        self.patients_file = os.path.join(self.data_dir, "patients_dataset.csv")
        self.controls_file = os.path.join(self.data_dir, "controls_dataset.csv")
        self.ontology_file = os.path.join(self.data_dir, "antipsychotic_ontology.json")

        self.df_patients = None
        self.df_controls = None
        self.ontology = None
        self.qc_log = {}

    def load_data(self):
        """Load raw datasets, harmonize units, and audit extreme data-entry errors."""
        for path, label in [
            (self.patients_file, "Patients"),
            (self.controls_file, "Controls"),
            (self.ontology_file, "Ontology"),
        ]:
            if not os.path.exists(path):
                raise FileNotFoundError(f"{label} file not found at {path}")

        raw_p = pd.read_csv(self.patients_file)
        raw_c = pd.read_csv(self.controls_file)
        with open(self.ontology_file, "r", encoding="utf-8") as f:
            self.ontology = json.load(f)

        self.df_patients = self._preprocess_patients(raw_p)
        self.df_controls = self._preprocess_controls(raw_c)
        return self.df_patients, self.df_controls, self.ontology

    def _preprocess_patients(self, df_raw):
        df = df_raw.copy()

        # 1. Unit harmonization:
        # WBC in raw CSV is recorded in x10 cells/uL (e.g., 726 = 7.26 x 10^3/uL).
        df["WBC_10e3"] = df["White_Blood_Cells"] / 100.0
        # Creatinine in raw CSV is recorded in Algerian/French clinical chemistry unit mg/L
        # (normal ~7-13 mg/L; multiply by 8.84 for umol/L).
        df["Creatinine_mgL"] = df["Creatinine"].astype(float)
        df["Creatinine_umolL"] = df["Creatinine_mgL"] * 8.84
        df["Total_Cholesterol"] = df["Cholesterol"].astype(float)
        df["TG_HDL_Ratio"] = df["Triglycerides"] / np.maximum(df["HDL"], 1e-5)

        # 2. Outlier quality control:
        # Lab_Code 76 has Platelets = 3303 x10^3/uL (physiologically impossible; 2nd max is 461).
        plt_outliers = df["Platelets"] > 1000.0
        self.qc_log["patient_platelet_outliers_n"] = int(plt_outliers.sum())
        self.qc_log["patient_platelet_outlier_codes"] = (
            df.loc[plt_outliers, "Lab_Code"].astype(int).tolist()
        )
        df["Platelets_raw"] = df["Platelets"].astype(float)
        plt_clean = df["Platelets"].where(~plt_outliers, np.nan)
        df["Platelets_for_cv"] = plt_clean.astype(float)
        df["Platelets_clean"] = plt_clean.fillna(plt_clean.median())

        # 3. Anthropometrics & binary external clinical variables
        df["BMI"] = df["Weight_kg"] / ((df["Height_cm"] / 100.0) ** 2)
        df["Sex_Female"] = (
            df["Sex"].astype(str).str.lower().str.contains("female|femme")
        ).astype(int)
        df["Smoker"] = (
            df["Smoking_Status"].astype(str).str.lower().str.strip() == "smoker"
        ).astype(int)
        df["Alcohol_Bin"] = (
            df["Alcohol_Consumption"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        df["Drugs_Psychotropics_Bin"] = (
            df["Drugs_and_Psychotropics"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        tx_cols = [c for c in df.columns if c.startswith("Treatment_")]
        df["Solian_Flag"] = df[tx_cols].apply(
            lambda r: int(any("solian" in str(v).lower() for v in r.dropna())), axis=1
        )
        df["Nozinan_Flag"] = df[tx_cols].apply(
            lambda r: int(any("nozinan" in str(v).lower() for v in r.dropna())), axis=1
        )
        df["CVD_Bin"] = (
            df["Cardiovascular_Diseases"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        df["Hypertension_Bin"] = (
            df["Hypertension"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        df["Diabetes_Bin"] = (
            df["Diabetes"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        df["Hepatic_Disease_Bin"] = (
            df["Hepatic_Diseases"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        df["Depressive_Bin"] = (
            df["Depressive_Disorder"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        df["Suicide_Attempt_Bin"] = (
            df["Suicide_Attempt"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)

        # Illness duration strata for sensitivity analysis (Reviewer #1 C1-C3)
        df["Illness_Stage"] = pd.cut(
            df["Duration_of_Illness_Years"],
            bins=[0, 5, 15, 100],
            labels=["Early (<=5 y)", "Intermediate (6-15 y)", "Chronic (>15 y)"],
        )

        # Impute any incidental missing values in numeric columns (none expected in labs)
        num_cols = df.select_dtypes(include=[np.number]).columns
        self.qc_log["patient_missing_before_imputation"] = {
            c: int(df[c].isna().sum()) for c in self.CLUSTERING_18_LABS if df[c].isna().sum() > 0
        }
        for col in self.CLUSTERING_18_LABS:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

        return df

    def _preprocess_controls(self, df_raw):
        df = df_raw.copy()
        df["WBC_10e3"] = df["White_Blood_Cells"] / 100.0
        df["Creatinine_mgL"] = df["Creatinine"].astype(float)
        df["Creatinine_umolL"] = df["Creatinine_mgL"] * 8.84
        df["Total_Cholesterol"] = df["Cholesterol"].astype(float)
        df["TG_HDL_Ratio"] = df["Triglycerides"] / np.maximum(df["HDL"], 1e-5)

        # Audit obvious control data-entry errors (Hb > 200 g/L, Hct > 60%)
        hb_out = df["Hemoglobin"] > 200.0
        hct_out = df["Hematocrit"] > 60.0
        self.qc_log["control_hb_outliers_n"] = int(hb_out.sum())
        self.qc_log["control_hct_outliers_n"] = int(hct_out.sum())
        df["Hemoglobin"] = df["Hemoglobin"].where(~hb_out, np.nan)
        df["Hemoglobin"] = df["Hemoglobin"].fillna(df["Hemoglobin"].median())
        df["Hematocrit"] = df["Hematocrit"].where(~hct_out, np.nan)
        df["Hematocrit"] = df["Hematocrit"].fillna(df["Hematocrit"].median())
        df["Platelets_clean"] = df["Platelets"].astype(float)

        df["Sex_Female"] = (
            df["Sex"].astype(str).str.lower().str.contains("female|femme")
        ).astype(int)
        df["Smoker"] = (
            df["Smoking_Status"].astype(str).str.lower().str.strip() == "smoker"
        ).astype(int)
        df["Alcohol_Bin"] = (
            df["Alcohol_Consumption"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        df["Drugs_Psychotropics_Bin"] = (
            df["Drugs"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int) if "Drugs" in df.columns else 0
        df["CVD_Bin"] = (
            df["Cardiovascular_Diseases"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        df["Hypertension_Bin"] = (
            df["Hypertension"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)
        df["Diabetes_Bin"] = (
            df["Diabetes"].astype(str).str.lower().str.strip() == "yes"
        ).astype(int)

        return df

    def get_clustering_matrix(self, df=None, log_transform=True):
        """
        Return standardized 18-biomarker matrix for strictly non-circular clustering.
        """
        if df is None:
            df = self.df_patients
        X_df = df[self.CLUSTERING_18_LABS].copy()
        if log_transform:
            for col in self.SKEWED_LABS:
                if col in X_df.columns:
                    X_df[col] = np.log1p(X_df[col].clip(lower=0))
        means = X_df.mean(axis=0)
        stds = X_df.std(axis=0, ddof=0).replace(0, 1.0)
        X_scaled = (X_df - means) / stds
        return X_scaled, list(self.CLUSTERING_18_LABS)
