"""
AMBI Calculator Module for SphezniaAnalysis
============================================
Implements the Antipsychotic Metabolic Burden Index (AMBI) composite formula,
AP-Load scoring from pharmacological ontology risk weights, metabolic comedication flags,
and polypharmacy metric calculations.
"""

import numpy as np
import pandas as pd
from scipy.stats import zscore


class AMBICalculator:
    """
    Computes Antipsychotic Metabolic Burden Index (AMBI) and pharmacological risk metrics.
    """

    def __init__(self, ontology=None):
        self.ontology = ontology

    def compute_ap_load(self, df_patients, ontology=None):
        """
        Calculates AP-Load (average metabolic risk weight of active antipsychotics)
        and Metabolic-Comedication-Flag for each patient.
        """
        if ontology is not None:
            self.ontology = ontology

        if self.ontology is None:
            raise ValueError("Pharmacological ontology dictionary must be provided.")

        ap_dict = self.ontology.get('antipsychotics', {})
        co_dict = self.ontology.get('comedications', {})

        treatment_cols = [c for c in df_patients.columns if 'Treatment' in c]

        ap_loads = []
        metabolic_flags = []
        poly_counts = []

        for idx, row in df_patients.iterrows():
            patient_meds = []
            for col in treatment_cols:
                med = str(row[col]).strip() if pd.notnull(row[col]) else ''
                if med and med.lower() != 'nan' and med != '0.0' and med != '0':
                    patient_meds.append(med)

            poly_counts.append(len(patient_meds))

            # AP Risk weights
            risk_weights = []
            has_metabolic_co = False

            for med in patient_meds:
                # Match in antipsychotics
                matched_ap = None
                for ap_name, ap_info in ap_dict.items():
                    if ap_name.lower() in med.lower() or med.lower() in ap_name.lower():
                        matched_ap = ap_info
                        break

                if matched_ap:
                    risk_weights.append(matched_ap['metabolic_risk_weight'])

                # Match in comedications
                matched_co = None
                for co_name, co_info in co_dict.items():
                    if co_name.lower() in med.lower() or med.lower() in co_name.lower():
                        matched_co = co_info
                        break

                if matched_co and matched_co.get('is_metabolic_flag', False):
                    has_metabolic_co = True

            # If no specific AP matched, fallback to 2.0 (typical cohort average) or mean of matched
            ap_load = np.mean(risk_weights) if len(risk_weights) > 0 else 2.0
            ap_loads.append(ap_load)
            metabolic_flags.append(1 if has_metabolic_co else 0)

        df_res = df_patients.copy()
        df_res['AP_Load'] = ap_loads
        df_res['Metabolic_Comedication_Flag'] = metabolic_flags
        df_res['Polypharmacy_Count'] = poly_counts

        return df_res

    def calculate_ambi_score(self, df_patients):
        """
        Computes the composite AMBI score:
        AMBI = 0.20*z(BMI) + 0.20*z(Glucose) + 0.15*z(Triglycerides) + 0.15*z(LDL/HDL)
               - 0.10*z(HDL) + 0.20*z(AP-Load) + 0.15*(Metabolic-Comedication-Flag)
        """
        df = df_patients.copy()

        if 'AP_Load' not in df.columns:
            if self.ontology is not None:
                df = self.compute_ap_load(df)
            else:
                df['AP_Load'] = 2.0
                df['Metabolic_Comedication_Flag'] = 0

        # Calculate LDL/HDL ratio
        if 'LDL' in df.columns and 'HDL' in df.columns:
            df['LDL_HDL_ratio'] = df['LDL'] / np.maximum(df['HDL'], 1e-5)
        else:
            df['LDL_HDL_ratio'] = 1.0

        # Standardize components (Z-score)
        z_bmi = zscore(df['BMI'].fillna(df['BMI'].median()))
        z_glucose = zscore(df['Glucose'].fillna(df['Glucose'].median()))
        z_tg = zscore(df['Triglycerides'].fillna(df['Triglycerides'].median()))
        z_ldl_hdl = zscore(df['LDL_HDL_ratio'].fillna(df['LDL_HDL_ratio'].median()))
        z_hdl = zscore(df['HDL'].fillna(df['HDL'].median()))
        z_ap_load = zscore(df['AP_Load'].fillna(df['AP_Load'].median()))
        meta_flag = df['Metabolic_Comedication_Flag'].values

        ambi_score = (
            0.20 * z_bmi +
            0.20 * z_glucose +
            0.15 * z_tg +
            0.15 * z_ldl_hdl -
            0.10 * z_hdl +
            0.20 * z_ap_load +
            0.15 * meta_flag
        )

        df['AMBI_Score'] = ambi_score
        return df
