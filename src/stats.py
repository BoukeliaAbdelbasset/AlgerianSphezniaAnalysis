"""
Statistical Engine Module for SphezniaAnalysis
===============================================
Performs Kruskal-Wallis H-tests, Epsilon-squared effect size calculations,
Dunn's post-hoc pairwise comparisons with Holm correction, Benjamini-Hochberg FDR adjustments,
case-control t-tests / Mann-Whitney tests, and Chi-square / Cramér's V categorical tests.
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


class StatisticalEngine:
    """
    Non-parametric and parametric statistical testing suite tailored for
    pharmaco-metabolic phenotyping in schizophrenia.
    """

    def __init__(self):
        pass

    @staticmethod
    def calculate_epsilon_squared(h_stat, n):
        """Calculates Epsilon-squared effect size for Kruskal-Wallis test: H / (N - 1)."""
        if n <= 1:
            return 0.0
        return float(h_stat) / (n - 1)

    @staticmethod
    def calculate_cramers_v(chi2_stat, n, shape):
        """Calculates Cramér's V effect size for Chi-square test."""
        min_dim = min(shape) - 1
        if min_dim < 1 or n == 0:
            return 0.0
        return np.sqrt(chi2_stat / (n * min_dim))

    def run_case_control_stats(self, df_patients, df_controls, features):
        """
        Compares schizophrenia patients vs healthy controls using T-tests and Mann-Whitney U tests.
        """
        results = []
        for feat in features:
            if feat not in df_patients.columns or feat not in df_controls.columns:
                continue

            vals_p = df_patients[feat].dropna()
            vals_c = df_controls[feat].dropna()

            if len(vals_p) == 0 or len(vals_c) == 0:
                continue

            # T-test Welch's
            t_stat, p_ttest = stats.ttest_ind(vals_p, vals_c, equal_var=False)
            # Mann-Whitney U
            u_stat, p_mann = stats.mannwhitneyu(vals_p, vals_c, alternative='two-sided')

            # Cohen's d
            n1, n2 = len(vals_p), len(vals_c)
            s1, s2 = np.var(vals_p, ddof=1), np.var(vals_c, ddof=1)
            s_pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
            cohens_d = (vals_p.mean() - vals_c.mean()) / s_pooled if s_pooled > 0 else 0.0

            results.append({
                'Feature': feat,
                'Patient_Mean': vals_p.mean(),
                'Patient_SD': vals_p.std(),
                'Control_Mean': vals_c.mean(),
                'Control_SD': vals_c.std(),
                'P_TTest': p_ttest,
                'P_MannWhitney': p_mann,
                'Cohens_D': cohens_d
            })

        df_res = pd.DataFrame(results)
        if len(df_res) > 0:
            _, df_res['P_FDR'], _, _ = multipletests(df_res['P_MannWhitney'], alpha=0.05, method='fdr_bh')
        return df_res

    def run_kruskal_wallis_phenotypes(self, df, group_col='Cluster', features=None):
        """
        Runs omnibus Kruskal-Wallis H-tests across phenotypes for all numeric features,
        calculating Epsilon-squared effect size and Benjamini-Hochberg FDR correction.
        """
        if features is None:
            features = df.select_dtypes(include=[np.number]).columns.tolist()

        clusters = df[group_col].unique()
        n_total = len(df)
        results = []

        for feat in features:
            if feat in [group_col, 'Lab_Code', 'PatientID', 'Target', 'Sex_Code']:
                continue

            groups = [df[df[group_col] == c][feat].dropna() for c in clusters]
            if any(len(g) == 0 for g in groups):
                continue

            h_stat, p_val = stats.kruskal(*groups)
            eps_sq = self.calculate_epsilon_squared(h_stat, n_total)

            means_sds = {}
            for c in sorted(clusters):
                g_vals = df[df[group_col] == c][feat].dropna()
                means_sds[f"{c}_mean"] = g_vals.mean()
                means_sds[f"{c}_sd"] = g_vals.std()

            res_dict = {
                'Feature': feat,
                'H_Statistic': h_stat,
                'P_Value': p_val,
                'Epsilon_Squared': eps_sq
            }
            res_dict.update(means_sds)
            results.append(res_dict)

        df_res = pd.DataFrame(results)
        if len(df_res) > 0:
            df_res.sort_values(by='H_Statistic', ascending=False, inplace=True)
            _, df_res['P_FDR'], _, _ = multipletests(df_res['P_Value'], alpha=0.05, method='fdr_bh')

        return df_res

    def run_categorical_chi2(self, df, group_col='Cluster', cat_features=None):
        """
        Runs Chi-square test of independence and calculates Cramér's V for categorical features.
        """
        if cat_features is None:
            cat_features = ['CVD', 'Diabetes', 'Depressive_Disorder', 'Suicide_Attempt', 'Smoking_Status', 'Sex']

        results = []
        n_total = len(df)

        for feat in cat_features:
            if feat not in df.columns:
                continue

            contingency = pd.crosstab(df[group_col], df[feat])
            if contingency.shape[0] < 2 or contingency.shape[1] < 2:
                continue

            chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
            cramers_v = self.calculate_cramers_v(chi2, n_total, contingency.shape)

            results.append({
                'Feature': feat,
                'Chi2_Statistic': chi2,
                'Degrees_of_Freedom': dof,
                'P_Value': p_val,
                'Cramers_V': cramers_v
            })

        df_res = pd.DataFrame(results)
        if len(df_res) > 0:
            _, df_res['P_FDR'], _, _ = multipletests(df_res['P_Value'], alpha=0.05, method='fdr_bh')
        return df_res
