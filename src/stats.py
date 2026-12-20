"""
Statistical Engine Module
=========================
Addresses Reviewer #1 (C8) and Reviewer #2 (M6, M7, M8):
  - Case-control comparisons: unadjusted Mann-Whitney/Welch + covariate-adjusted OLS
    (adjusting for Age, Sex, Smoking, Alcohol, Diabetes, Hypertension) + non-smoker/non-diabetic
    stratified sensitivity analysis.
  - Omnibus Kruskal-Wallis with exact Tomczak & Tomczak epsilon-squared:
    eps^2 = (H - k + 1) / (N - k), reporting both raw and clamped [0, 1] values.
  - Dunn's post-hoc pairwise comparisons with Holm-Bonferroni correction.
  - Explicit Benjamini-Hochberg FDR families (separating clustering labs from
    held-out external clinical validators).
  - Chi-square tests with Cramér's V effect sizes.
"""

import numpy as np
import pandas as pd
from scipy import stats


def benjamini_hochberg(pvals):
    """Exact Benjamini-Hochberg FDR adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / (i + 1))
        adj[i] = val
        prev = val
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def holm_bonferroni(pvals):
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for i, idx in enumerate(order):
        val = min(1.0, max(prev, p[idx] * (m - i)))
        adj[idx] = val
        prev = val
    return adj


def dunn_posthoc_holm(df, value_col, group_col, group_order):
    """
    Exact Dunn's post-hoc pairwise z-tests with tie correction and Holm adjustment
    following Kruskal-Wallis omnibus test.
    """
    sub = df[[value_col, group_col]].dropna()
    ranks = stats.rankdata(sub[value_col].values)
    n = len(sub)
    # Tie correction factor
    _, counts = np.unique(sub[value_col].values, return_counts=True)
    tie_corr = np.sum(counts ** 3 - counts) / (12.0 * (n - 1)) if n > 1 else 0.0
    var_base = (n * (n + 1)) / 12.0 - tie_corr

    sub = sub.copy()
    sub["_rank"] = ranks
    grp_means = sub.groupby(group_col)["_rank"].mean()
    grp_ns = sub.groupby(group_col)["_rank"].count()

    pairs = []
    raw_ps = []
    for i in range(len(group_order)):
        for j in range(i + 1, len(group_order)):
            g1, g2 = group_order[i], group_order[j]
            n1, n2 = grp_ns.get(g1, 0), grp_ns.get(g2, 0)
            if n1 == 0 or n2 == 0:
                continue
            se = np.sqrt(var_base * (1.0 / n1 + 1.0 / n2))
            z = (grp_means[g1] - grp_means[g2]) / se if se > 0 else 0.0
            p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
            pairs.append((g1, g2, float(z), float(p)))
            raw_ps.append(p)

    adj_ps = holm_bonferroni(raw_ps)
    out = {}
    short = {
        "Inflammatory-Cardiometabolic": "Inf",
        "Dysglycemic-Anemic": "DysG",
        "Relatively Preserved / Low-Inflammatory": "DysL",
    }
    for (g1, g2, z, p_raw), p_h in zip(pairs, adj_ps):
        key = f"Dunn_{short.get(g1, g1)}_vs_{short.get(g2, g2)}_pHolm"
        out[key] = float(p_h)
    return out


class StatisticalEngine:
    """Comprehensive non-parametric, covariate-adjusted, and categorical testing suite."""

    PARTITION_ORDER = [
        "Inflammatory-Cardiometabolic",
        "Dysglycemic-Anemic",
        "Relatively Preserved / Low-Inflammatory",
    ]

    @staticmethod
    def epsilon_squared_tomczak(h_stat, n, k):
        """
        Tomczak & Tomczak (2014) unbiased Kruskal-Wallis effect size:
          eps^2 = (H - k + 1) / (N - k)
        Returns (raw_eps2, clamped_eps2). Raw eps^2 can be slightly negative when H < k - 1.
        """
        if n <= k:
            return 0.0, 0.0
        raw = float((h_stat - k + 1.0) / (n - k))
        return raw, max(0.0, raw)

    @staticmethod
    def cramers_v(chi2_stat, n, shape):
        min_dim = min(shape) - 1
        if min_dim < 1 or n == 0:
            return 0.0
        return float(np.sqrt(chi2_stat / (n * min_dim)))

    def run_case_control_analysis(self, df_patients, df_controls, features, skewed_features):
        """
        Unadjusted (Mann-Whitney U, Welch's t, Cohen's d, BH-FDR) AND
        covariate-adjusted OLS (adjusting for Age, Sex, Smoking, Alcohol, Diabetes, Hypertension),
        plus non-smoker & non-diabetic stratified sensitivity analysis.
        """
        cov_cols = ["Age", "Sex_Female", "Smoker", "Alcohol_Bin", "Diabetes_Bin", "Hypertension_Bin"]
        shared_feats = list(dict.fromkeys(cov_cols + [f for f in features if f in df_patients.columns and f in df_controls.columns]))
        comb = pd.concat(
            [
                df_patients[shared_feats].assign(Case=1),
                df_controls[shared_feats].assign(Case=0),
            ],
            ignore_index=True,
        )

        # Stratified non-smoker, non-diabetic subsample
        p_ns = df_patients[(df_patients["Smoker"] == 0) & (df_patients["Diabetes_Bin"] == 0)]
        c_ns = df_controls[(df_controls["Smoker"] == 0) & (df_controls["Diabetes_Bin"] == 0)]

        rows = []
        for feat in features:
            if feat not in df_patients.columns or feat not in df_controls.columns:
                continue
            vp = df_patients[feat].dropna()
            vc = df_controls[feat].dropna()
            if len(vp) == 0 or len(vc) == 0:
                continue

            _, p_mw = stats.mannwhitneyu(vp, vc, alternative="two-sided")
            n1, n2 = len(vp), len(vc)
            sp = np.sqrt(((n1 - 1) * vp.var(ddof=1) + (n2 - 1) * vc.var(ddof=1)) / (n1 + n2 - 2))
            d_val = (vp.mean() - vc.mean()) / sp if sp > 0 else 0.0

            # Covariate-adjusted OLS (log1p for skewed markers; exclude feat itself from covariates)
            adj_covs = [c for c in cov_cols if c != feat]
            sub = comb[["Case"] + adj_covs + [feat]].dropna()
            y = np.log1p(sub[feat].clip(lower=0).values) if feat in skewed_features else sub[feat].values
            X = np.column_stack([np.ones(len(sub)), sub[["Case"] + adj_covs].values])
            beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ beta
            dof = len(sub) - X.shape[1]
            s2 = np.sum(resid ** 2) / dof
            se = np.sqrt(np.maximum(np.diag(s2 * np.linalg.pinv(X.T @ X)), 1e-12))
            t_case = float(beta[1] / se[1])
            p_adj = float(2.0 * (1.0 - stats.t.cdf(abs(t_case), df=dof)))

            # Stratified non-smoker, non-diabetic comparison
            vp_ns = p_ns[feat].dropna()
            vc_ns = c_ns[feat].dropna()
            _, p_ns_mw = stats.mannwhitneyu(vp_ns, vc_ns, alternative="two-sided") if len(vp_ns) > 2 else (np.nan, np.nan)

            rows.append({
                "Feature": feat,
                "Patient_Mean": round(float(vp.mean()), 2),
                "Patient_SD": round(float(vp.std()), 2),
                "Patient_Median": round(float(vp.median()), 2),
                "Control_Mean": round(float(vc.mean()), 2),
                "Control_SD": round(float(vc.std()), 2),
                "Control_Median": round(float(vc.median()), 2),
                "Cohens_d": round(float(d_val), 3),
                "P_Unadjusted_MW": float(p_mw),
                "Adj_Beta_Case": round(float(beta[1]), 3),
                "Adj_t_Case": round(t_case, 2),
                "P_Covariate_Adjusted": float(p_adj),
                "NonSmoker_NonDM_Patient_Mean": round(float(vp_ns.mean()), 2),
                "NonSmoker_NonDM_Control_Mean": round(float(vc_ns.mean()), 2),
                "P_NonSmoker_NonDM": float(p_ns_mw),
            })

        res = pd.DataFrame(rows)
        res["P_FDR_Unadjusted"] = benjamini_hochberg(res["P_Unadjusted_MW"].values)
        res["P_FDR_Adjusted"] = benjamini_hochberg(res["P_Covariate_Adjusted"].values)
        return res

    def run_kruskal_wallis_family(self, df, features, family_name, group_col="Partition"):
        """
        Run omnibus Kruskal-Wallis + Tomczak eps^2 + Dunn's Holm post-hoc +
        family-specific Benjamini-Hochberg FDR across the 3 exploratory partitions.
        """
        rows = []
        k = len(self.PARTITION_ORDER)
        for feat in features:
            if feat not in df.columns:
                continue
            groups = [df[df[group_col] == g][feat].dropna().values for g in self.PARTITION_ORDER]
            if any(len(g) == 0 for g in groups):
                continue
            n_tot = sum(len(g) for g in groups)
            h_stat, p_val = stats.kruskal(*groups)
            eps_raw, eps_clamped = self.epsilon_squared_tomczak(h_stat, n_tot, k)
            dunn = dunn_posthoc_holm(df, feat, group_col, self.PARTITION_ORDER)

            row = {
                "Family": family_name,
                "Feature": feat,
                "Inf_Mean": round(float(np.mean(groups[0])), 2),
                "Inf_SD": round(float(np.std(groups[0], ddof=1)), 2),
                "DysG_Mean": round(float(np.mean(groups[1])), 2),
                "DysG_SD": round(float(np.std(groups[1], ddof=1)), 2),
                "DysL_Mean": round(float(np.mean(groups[2])), 2),
                "DysL_SD": round(float(np.std(groups[2], ddof=1)), 2),
                "H_Statistic": round(float(h_stat), 2),
                "P_Value": float(p_val),
                "Epsilon2_Raw": round(eps_raw, 3),
                "Epsilon2_Clamped": round(eps_clamped, 3),
            }
            row.update(dunn)
            rows.append(row)

        res = pd.DataFrame(rows)
        if len(res) > 0:
            res["P_FDR"] = benjamini_hochberg(res["P_Value"].values)
            res.sort_values(by="H_Statistic", ascending=False, inplace=True)
        return res

    def run_categorical_chi2(self, df, cat_features, group_col="Partition"):
        """Chi-square tests with Cramér's V and family-wise BH-FDR across partitions."""
        rows = []
        n_tot = len(df)
        for feat in cat_features:
            if feat not in df.columns:
                continue
            ct = pd.crosstab(
                pd.Categorical(df[group_col], categories=self.PARTITION_ORDER, ordered=True),
                df[feat],
            )
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                continue
            chi2, p_val, dof, _ = stats.chi2_contingency(ct)
            v = self.cramers_v(chi2, n_tot, ct.shape)

            # Prevalence of positive class (1) per partition
            prev = {}
            for g in self.PARTITION_ORDER:
                sub = df[df[group_col] == g][feat]
                cnt = int((sub == 1).sum())
                prev[g] = f"{cnt} ({cnt / len(sub) * 100.0:.1f}%)"

            rows.append({
                "Feature": feat,
                "Inflammatory_n_pct": prev["Inflammatory-Cardiometabolic"],
                "Dysglycemic_n_pct": prev["Dysglycemic-Anemic"],
                "Dyslipidemic_n_pct": prev["Relatively Preserved / Low-Inflammatory"],
                "Chi2": round(float(chi2), 2),
                "df": int(dof),
                "Cramers_V": round(v, 3),
                "P_Value": float(p_val),
            })

        res = pd.DataFrame(rows)
        if len(res) > 0:
            res["P_FDR"] = benjamini_hochberg(res["P_Value"].values)
        return res
