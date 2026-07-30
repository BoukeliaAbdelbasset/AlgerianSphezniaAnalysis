"""
Data Loader Module for SphezniaAnalysis
========================================
Handles dataset loading, column mapping, BMI computation, 
23 core biomarker standardization, and case-control preprocessing.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class DataLoader:
    """
    Data loading and preprocessing pipeline for Schizophrenia Pharmaco-Metabolic Analysis.
    """

    CORE_23_FEATURES = [
        'CRP', 'ESR', 'Glucose', 'Triglycerides', 'HDL', 'LDL', 
        'Total_Cholesterol', 'GGT', 'Uric_Acid', 'White_Blood_Cells', 
        'Red_Blood_Cells', 'Hemoglobin', 'Hematocrit', 'Platelets', 
        'AST_GOT', 'ALT_GPT', 'Urea', 'Creatinine', 'Total_Bilirubin',
        'Age', 'Duration_of_Illness_Years', 'BMI', 'Smoking_Status'
    ]

    LAB_MARKERS_ONLY = [
        'CRP', 'ESR', 'Glucose', 'Triglycerides', 'HDL', 'LDL', 
        'Total_Cholesterol', 'GGT', 'Uric_Acid', 'White_Blood_Cells', 
        'Red_Blood_Cells', 'Hemoglobin', 'Hematocrit', 'Platelets', 
        'AST_GOT', 'ALT_GPT', 'Urea', 'Creatinine', 'Total_Bilirubin',
        'Age', 'Duration_of_Illness_Years', 'BMI'
    ]

    def __init__(self, data_dir=None):
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.data_dir = os.path.join(base_dir, 'data')
        else:
            self.data_dir = data_dir

        self.patients_file = os.path.join(self.data_dir, 'patients_dataset.csv')
        self.controls_file = os.path.join(self.data_dir, 'controls_dataset.csv')
        self.ontology_file = os.path.join(self.data_dir, 'antipsychotic_ontology.json')

        self.df_patients = None
        self.df_controls = None
        self.ontology = None
        self.scaler = StandardScaler()

    def load_data(self):
        """Loads patients, controls, and pharmacological ontology."""
        if not os.path.exists(self.patients_file):
            raise FileNotFoundError(f"Patients dataset not found at {self.patients_file}")
        if not os.path.exists(self.controls_file):
            raise FileNotFoundError(f"Controls dataset not found at {self.controls_file}")
        if not os.path.exists(self.ontology_file):
            raise FileNotFoundError(f"Ontology file not found at {self.ontology_file}")

        self.df_patients = pd.read_csv(self.patients_file)
        self.df_controls = pd.read_csv(self.controls_file)

        with open(self.ontology_file, 'r', encoding='utf-8') as f:
            self.ontology = json.load(f)

        self._preprocess_patients()
        self._preprocess_controls()

        return self.df_patients, self.df_controls, self.ontology

    def _preprocess_patients(self):
        """Preprocesses patient data, calculates BMI if needed, handles missing values."""
        df = self.df_patients.copy()

        # Compute BMI if missing but Height and Weight are present
        if 'BMI' not in df.columns or df['BMI'].isnull().all():
            if 'Weight_kg' in df.columns and 'Height_cm' in df.columns:
                height_m = df['Height_cm'] / 100.0
                df['BMI'] = df['Weight_kg'] / (height_m ** 2)
            else:
                df['BMI'] = 28.9 # Cohort mean fallback

        # Fill total cholesterol if missing
        if 'Total_Cholesterol' not in df.columns or df['Total_Cholesterol'].isnull().any():
            if 'Cholesterol' in df.columns:
                df['Total_Cholesterol'] = df['Cholesterol']

        # Encode Smoking_Status to binary numeric (Smoker=1, Non-smoker=0)
        if 'Smoking_Status' in df.columns:
            df['Smoking_Status'] = df['Smoking_Status'].astype(str).str.lower().map(
                lambda v: 1 if 'smoke' in v and 'non' not in v else 0
            )

        # Encode Sex to binary numeric
        if 'Sex' in df.columns:
            df['Sex_Code'] = df['Sex'].astype(str).str.lower().map(
                lambda v: 1 if 'female' in v or 'femme' in v else 0
            )

        # Impute numeric features with column medians
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].apply(lambda col: col.fillna(col.median()))

        self.df_patients = df

    def _preprocess_controls(self):
        """Preprocesses healthy control data."""
        df = self.df_controls.copy()
        if 'Total_Cholesterol' not in df.columns and 'Cholesterol' in df.columns:
            df['Total_Cholesterol'] = df['Cholesterol']

        if 'Smoking_Status' in df.columns:
            df['Smoking_Status'] = df['Smoking_Status'].astype(str).str.lower().map(
                lambda v: 1 if 'smoke' in v and 'non' not in v else 0
            )

        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].apply(lambda col: col.fillna(col.median()))
        self.df_controls = df

    def get_standardized_features(self, df=None, features=None):
        """
        Standardizes selected numerical features to zero mean and unit variance (Z-score).
        """
        if df is None:
            df = self.df_patients
        if features is None:
            features = [f for f in self.CORE_23_FEATURES if f in df.columns]

        X = df[features].copy()
        X_scaled = self.scaler.fit_transform(X)
        df_scaled = pd.DataFrame(X_scaled, columns=features, index=df.index)
        return df_scaled, features
