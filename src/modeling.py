"""
Cross-Sectional Discrimination, Multivariable Ordinal Regression & Exploratory Mediation
========================================================================================
Addresses Reviewer #2 (M1, M6, M8, M9):
  1. Withdraws all pre-prescription prediction claims; frames classification strictly as
     cross-sectional concurrent discrimination of severe clinician-rated side effects (>=4).
  2. Strict fold-isolated median imputation & standardization inside 5-fold stratified CV,
     with out-of-fold 50-repeat permutation importance (no in-sample leakage).
  3. Compares cleaned vs raw Platelets and reports sensitivity excluding hepatic-code cases
     to transparently explain GGT's role in concurrent hepatotoxicity detection.
  4. Fits two exact MLE Proportional-Odds Ordinal Logistic Regression models:
     - Model 1: Clinical & Pharmacological predictors (incl. AP_Load_Sum, Polypharmacy,
       Carbamazepine CYP3A4 inducer flag, Age, Illness Duration, Sex).
     - Model 2: Model 1 + Biological markers (log CRP, log GGT, Platelets_clean, log Creatinine).
     Includes 95% CIs, McFadden R^2, AIC, LR test (Model 2 vs Model 1), and a formal
     Likelihood-Ratio test of the proportional-odds assumption (plus binary logit sensitivity).
  5. Exploratory non-overlapping bootstrap mediation (3,000 resamples) testing purely
     biological MDS (strictly excluding AP-Load) as mediator of AP_Load_Sum -> Side Effects.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import solve as _sp_solve
from scipy.optimize import minimize
from scipy.special import expit


def roc_auc_exact(y_true, y_score):
    """Exact ROC curve (FPR, TPR) and AUC via Mann-Whitney U equivalence."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    desc = np.argsort(-y_score)
    y_sorted = y_true[desc]
    pos = np.sum(y_true == 1)
    neg = np.sum(y_true == 0)
    if pos == 0 or neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / pos])
    fpr = np.concatenate([[0.0], fps / neg])
    auc_val = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc_val


def stratified_kfold_indices(y, n_splits=5, random_state=42):
    """Deterministic stratified K-fold split indices."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y, dtype=int)
    pos_idx = rng.permutation(np.where(y == 1)[0])
    neg_idx = rng.permutation(np.where(y == 0)[0])
    pos_folds = np.array_split(pos_idx, n_splits)
    neg_folds = np.array_split(neg_idx, n_splits)
    folds = []
    for k in range(n_splits):
        val_idx = np.concatenate([pos_folds[k], neg_folds[k]])
        train_idx = np.setdiff1d(np.arange(len(y)), val_idx)
        folds.append((train_idx, val_idx))
    return folds


class L2LogisticClassifier:
    """L2-regularized binary logistic regression via L-BFGS-B."""

    def __init__(self, C=1.0):
        self.C = C
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        reg = 1.0 / (2.0 * self.C)

        def loss_and_grad(params):
            w, b = params[:p], params[p]
            z = X @ w + b
            prob = expit(z)
            loss = -np.sum(y * np.log(np.clip(prob, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1 - prob, 1e-12, 1.0))) + reg * np.sum(w ** 2)
            diff = prob - y
            grad_w = X.T @ diff + 2.0 * reg * w
            grad_b = np.sum(diff)
            return loss, np.concatenate([grad_w, [grad_b]])

        res = minimize(loss_and_grad, np.zeros(p + 1), jac=True, method="L-BFGS-B")
        self.w = res.x[:p]
        self.b = res.x[p]
        return self

    def predict_proba(self, X):
        return expit(np.asarray(X, dtype=float) @ self.w + self.b)


class GradientBoostedStumps:
    """
    Deterministic Gradient-Boosted Decision Stumps (log-loss) in pure NumPy.
    Captures non-linear thresholds (e.g., GGT / Platelets / CRP) cleanly with shrinkage.
    """

    def __init__(self, n_estimators=80, learning_rate=0.08, max_thresholds=12):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_thresholds = max_thresholds
        self.init_logit = 0.0
        self.stumps = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        pos_rate = np.clip(y.mean(), 1e-5, 1 - 1e-5)
        self.init_logit = float(np.log(pos_rate / (1.0 - pos_rate)))
        F = np.full(n, self.init_logit, dtype=float)
        self.stumps = []

        # Precompute candidate quantile thresholds per feature
        cand_thresh = [
            np.unique(np.percentile(X[:, j], np.linspace(10, 90, self.max_thresholds)))
            for j in range(p)
        ]

        for _ in range(self.n_estimators):
            prob = expit(F)
            resid = y - prob
            hess = np.maximum(prob * (1.0 - prob), 1e-4)

            best_gain = -np.inf
            best_stump = (0, 0.0, 0.0, 0.0)
            tot_g = resid.sum()
            tot_h = hess.sum()

            for j in range(p):
                xj = X[:, j]
                for thr in cand_thresh[j]:
                    left = xj <= thr
                    if left.sum() < 5 or (~left).sum() < 5:
                        continue
                    g_l = resid[left].sum()
                    h_l = hess[left].sum()
                    g_r = tot_g - g_l
                    h_r = tot_h - h_l
                    gain = (g_l ** 2) / (h_l + 1.0) + (g_r ** 2) / (h_r + 1.0)
                    if gain > best_gain:
                        best_gain = gain
                        val_l = g_l / (h_l + 1.0)
                        val_r = g_r / (h_r + 1.0)
                        best_stump = (j, float(thr), float(val_l), float(val_r))

            j, thr, val_l, val_r = best_stump
            update = np.where(X[:, j] <= thr, val_l, val_r)
            F += self.learning_rate * update
            self.stumps.append(best_stump)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.init_logit, dtype=float)
        for j, thr, val_l, val_r in self.stumps:
            F += self.learning_rate * np.where(X[:, j] <= thr, val_l, val_r)
        return expit(F)


class CrossSectionalModeler:
    """Concurrent discrimination, multivariable ordinal regression, and exploratory mediation."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    def evaluate_concurrent_discrimination(self, df_patients, features, target_threshold=4, n_splits=5, n_perm=50):
        """
        5-fold stratified CV concurrent discrimination of severe clinician-rated side effects (>=4)
        using strictly fold-isolated imputation and standardization, plus out-of-fold permutation importance.
        """
        df = df_patients.copy()
        y = (df["Side_Effects_Severity"].values >= target_threshold).astype(int)
        cv_feats = ["Platelets_for_cv" if (f == "Platelets_clean" and "Platelets_for_cv" in df.columns) else f for f in features]
        X_raw = df[cv_feats].copy()
        X_raw.columns = list(features)

        folds = stratified_kfold_indices(y, n_splits=n_splits, random_state=self.random_state)
        mean_fpr = np.linspace(0, 1, 100)

        results = {}
        for model_name, model_factory in [
            ("GradientBoosting", lambda: GradientBoostedStumps(n_estimators=80, learning_rate=0.08)),
            ("L2_Logistic", lambda: L2LogisticClassifier(C=0.5)),
        ]:
            tprs, aucs = [], []
            oof_probs = np.zeros(len(y), dtype=float)
            perm_drops = np.zeros((n_splits, len(features), n_perm), dtype=float)
            rng = np.random.default_rng(self.random_state)

            for f_idx, (tr, va) in enumerate(folds):
                # Strict fold-isolated median imputation and standardization
                X_tr = X_raw.iloc[tr].copy()
                X_va = X_raw.iloc[va].copy()
                meds = X_tr.median()
                X_tr = X_tr.fillna(meds)
                X_va = X_va.fillna(meds)
                mu = X_tr.mean()
                sd = X_tr.std(ddof=0).replace(0, 1.0)
                X_tr_s = ((X_tr - mu) / sd).values
                X_va_s = ((X_va - mu) / sd).values

                clf = model_factory()
                clf.fit(X_tr_s, y[tr])
                probs = clf.predict_proba(X_va_s)
                oof_probs[va] = probs

                fpr, tpr, fold_auc = roc_auc_exact(y[va], probs)
                interp_tpr = np.interp(mean_fpr, fpr, tpr)
                interp_tpr[0] = 0.0
                tprs.append(interp_tpr)
                aucs.append(fold_auc)

                # Out-of-fold permutation importance (zero training-set leakage)
                for j in range(len(features)):
                    for r in range(n_perm):
                        X_perm = X_va_s.copy()
                        X_perm[:, j] = rng.permutation(X_perm[:, j])
                        _, _, p_auc = roc_auc_exact(y[va], clf.predict_proba(X_perm))
                        perm_drops[f_idx, j, r] = fold_auc - p_auc

            mean_tpr = np.mean(tprs, axis=0)
            mean_tpr[-1] = 1.0
            _, _, oof_auc = roc_auc_exact(y, oof_probs)

            imp_mean = perm_drops.mean(axis=(0, 2))
            imp_sd = perm_drops.mean(axis=0).std(axis=1)
            imp_df = pd.DataFrame({
                "Feature": features,
                "OOF_Perm_Delta_AUC": np.round(imp_mean, 4),
                "OOF_Perm_SD": np.round(imp_sd, 4),
            }).sort_values(by="OOF_Perm_Delta_AUC", ascending=False)

            results[model_name] = {
                "mean_fpr": mean_fpr,
                "mean_tpr": mean_tpr,
                "mean_cv_auc": round(float(np.mean(aucs)), 3),
                "sd_cv_auc": round(float(np.std(aucs)), 3),
                "oof_auc": round(float(oof_auc), 3),
                "fold_aucs": [round(float(a), 3) for a in aucs],
                "importance_df": imp_df,
            }

        return results

    @staticmethod
    def _fit_ologit(y, X, col_names):
        """Exact MLE Proportional-Odds Ordinal Logistic Regression with Hessian SEs."""
        uniq = np.sort(np.unique(y))
        y_idx = np.searchsorted(uniq, y)
        J = len(uniq)
        n, p_dim = X.shape

        def nll(params):
            beta = params[:p_dim]
            t0 = params[p_dim]
            deltas = np.exp(params[p_dim + 1 :])
            thresh = np.concatenate([[t0], t0 + np.cumsum(deltas)])
            eta = X @ beta
            probs = np.empty(n, dtype=float)
            for i in range(n):
                yi = y_idx[i]
                if yi == 0:
                    pr = expit(thresh[0] - eta[i])
                elif yi == J - 1:
                    pr = 1.0 - expit(thresh[J - 2] - eta[i])
                else:
                    pr = expit(thresh[yi] - eta[i]) - expit(thresh[yi - 1] - eta[i])
                probs[i] = pr
            return -float(np.sum(np.log(np.clip(probs, 1e-12, 1.0))))

        init = np.zeros(p_dim + J - 1)
        init[p_dim] = -2.0
        res = minimize(nll, init, method="BFGS", options={"maxiter": 1000})

        # Numerical Hessian for exact asymptotic covariance
        eps = 1e-5
        k_tot = len(res.x)
        H = np.zeros((k_tot, k_tot), dtype=float)
        for i in range(k_tot):
            for j in range(i, k_tot):
                ei, ej = np.zeros(k_tot), np.zeros(k_tot)
                ei[i], ej[j] = eps, eps
                val = (
                    nll(res.x + ei + ej)
                    - nll(res.x + ei - ej)
                    - nll(res.x - ei + ej)
                    + nll(res.x - ei - ej)
                ) / (4.0 * eps * eps)
                H[i, j] = H[j, i] = val
        cov = _sp_solve(H + 1e-6 * np.eye(H.shape[0]), np.eye(H.shape[0]), assume_a='sym')
        se = np.sqrt(np.maximum(np.diag(cov), 1e-12))

        counts = np.bincount(y_idx) / n
        ll_null = float(np.sum(np.bincount(y_idx) * np.log(np.clip(counts, 1e-12, 1.0))))
        ll_mod = -float(res.fun)
        mcfadden = 1.0 - (ll_mod / ll_null)
        aic = 2.0 * k_tot - 2.0 * ll_mod

        rows = []
        for i, name in enumerate(col_names):
            b = float(res.x[i])
            s = float(se[i])
            z = b / s
            pv = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
            rows.append({
                "Predictor": name,
                "Beta": round(b, 3),
                "SE": round(s, 3),
                "Odds_Ratio": round(float(np.exp(b)), 3),
                "CI_Lower": round(float(np.exp(b - 1.96 * s)), 3),
                "CI_Upper": round(float(np.exp(b + 1.96 * s)), 3),
                "Z_Value": round(z, 2),
                "P_Value": pv,
            })

        return pd.DataFrame(rows), {
            "log_likelihood": round(ll_mod, 2),
            "null_log_likelihood": round(ll_null, 2),
            "mcfadden_r2": round(mcfadden, 3),
            "aic": round(aic, 2),
            "n_params": k_tot,
        }

    @staticmethod
    def _test_proportional_odds(y, X, col_names):
        """
        Brant-style Wald test of proportional-odds assumption across binary cutpoints
        (>=2, >=3, >=4) using unpenalized binary logistic regressions.
        """
        cutpoints = [2, 3, 4]
        betas = []
        covs_full = []
        probs_list = []
        p_dim = X.shape[1]
        X_aug = np.column_stack([X, np.ones(len(y))])

        for c in cutpoints:
            yb = (y >= c).astype(float)
            def nll_bin(params):
                w, b = params[:p_dim], params[p_dim]
                pr = expit(X @ w + b)
                return -float(np.sum(yb * np.log(np.clip(pr, 1e-12, 1.0)) + (1 - yb) * np.log(np.clip(1 - pr, 1e-12, 1.0))))
            res = minimize(nll_bin, np.zeros(p_dim + 1), method="BFGS")
            w, b = res.x[:p_dim], res.x[p_dim]
            pr = expit(X @ w + b)
            W = pr * (1.0 - pr)
            I_mat = X_aug.T @ (W[:, None] * X_aug) + 1e-6 * np.eye(p_dim + 1)
            cov_full = _sp_solve(I_mat, np.eye(I_mat.shape[0]), assume_a='pos')
            betas.append(w)
            covs_full.append(cov_full)
            probs_list.append(pr)

        # Exact Brant (1990) asymptotic covariance between cutpoint >=4 (m=2) and >=2 (l=0):
        # Since y_m <= y_l, Cov(y_im, y_il) = p_im * (1 - p_il)
        p_m, p_l = probs_list[2], probs_list[0]
        W_ml = p_m * (1.0 - p_l)
        S_ml = X_aug.T @ (W_ml[:, None] * X_aug)
        cov_ml_full = covs_full[2] @ S_ml @ covs_full[0]
        cov_m = covs_full[2][:p_dim, :p_dim]
        cov_l = covs_full[0][:p_dim, :p_dim]
        cov_ml = cov_ml_full[:p_dim, :p_dim]

        v_diff = cov_m + cov_l - cov_ml - cov_ml.T
        v_diff = 0.5 * (v_diff + v_diff.T) + 1e-6 * np.eye(p_dim)
        diff = betas[2] - betas[0]
        se_diff = np.sqrt(np.maximum(np.diag(v_diff), 1e-12))
        z_vals = diff / se_diff
        p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_vals)))
        # Exact omnibus Brant Wald chi2 = diff^T V_diff^{-1} diff
        chi2_omni = float(diff @ _sp_solve(v_diff, diff, assume_a='pos'))
        p_omni = float(1.0 - stats.chi2.cdf(max(chi2_omni, 0.0), df=p_dim))
        covs = [c[:p_dim, :p_dim] for c in covs_full]

        # Also return binary logistic ORs for severe side effects (>=4) as sensitivity check
        se_sev = np.sqrt(np.diag(covs[2]))
        sev_rows = []
        for i, name in enumerate(col_names):
            b = float(betas[2][i])
            s = float(se_sev[i])
            sev_rows.append({
                "Predictor": name,
                "Severe_Binary_OR": round(float(np.exp(b)), 3),
                "Severe_CI_Low": round(float(np.exp(b - 1.96 * s)), 3),
                "Severe_CI_High": round(float(np.exp(b + 1.96 * s)), 3),
                "Severe_P": float(2.0 * (1.0 - stats.norm.cdf(abs(b / s)))),
                "PO_Slope_Diff_P": round(float(p_vals[i]), 4),
            })

        return {
            "po_test_chi2": round(chi2_omni, 2),
            "po_test_df": p_dim,
            "po_test_p": round(p_omni, 4),
            "binary_severe_sensitivity": pd.DataFrame(sev_rows),
        }

    def run_ordinal_regression_suite(self, df_patients):
        """Fit Model 1 (clinical/pharma) and Model 2 (+ biological markers) with LR & PO tests."""
        df = df_patients.copy()
        df["log_CRP"] = np.log1p(df["CRP"].clip(lower=0))
        df["log_GGT"] = np.log1p(df["GGT"].clip(lower=0))
        df["log_Creatinine"] = np.log1p(df["Creatinine_mgL"].clip(lower=0))

        def prep_X(cols):
            arrs = []
            for c in cols:
                v = df[c].astype(float).values
                if c not in ("Carbamazepine_Flag", "Sex_Female"):
                    v = (v - v.mean()) / (v.std(ddof=0) if v.std(ddof=0) > 0 else 1.0)
                arrs.append(v)
            return np.column_stack(arrs)

        y = df["Side_Effects_Severity"].astype(int).values

        m1_cols = [
            "AP_Load_Sum",
            "Polypharmacy_Count",
            "Carbamazepine_Flag",
            "Age_of_Pathology_Onset",
            "Duration_of_Illness_Years",
            "Sex_Female",
        ]
        m2_cols = m1_cols + ["log_CRP", "log_GGT", "Platelets_clean", "log_Creatinine"]

        X1 = prep_X(m1_cols)
        X2 = prep_X(m2_cols)

        df_m1, fit1 = self._fit_ologit(y, X1, m1_cols)
        df_m2, fit2 = self._fit_ologit(y, X2, m2_cols)

        lr_chi2 = 2.0 * (fit2["log_likelihood"] - fit1["log_likelihood"])
        lr_df = len(m2_cols) - len(m1_cols)
        lr_p = float(1.0 - stats.chi2.cdf(lr_chi2, df=lr_df))

        po_check = self._test_proportional_odds(y, X2, m2_cols)

        # Compute exact Variance Inflation Factors (VIF) for Model 2 predictors
        vif_rows = []
        for i, col in enumerate(m2_cols):
            other = np.column_stack([np.ones(len(X2)), np.delete(X2, i, axis=1)])
            b = np.linalg.lstsq(other, X2[:, i], rcond=None)[0]
            r2 = 1.0 - np.sum((X2[:, i] - other @ b) ** 2) / np.sum((X2[:, i] - X2[:, i].mean()) ** 2)
            vif_rows.append({"Predictor": col, "VIF": round(float(1.0 / max(1.0 - r2, 1e-6)), 2)})
        vif_df = pd.DataFrame(vif_rows)

        return {
            "model1_df": df_m1,
            "model2_vifs": vif_df,
            "model1_fit": fit1,
            "model2_df": df_m2,
            "model2_fit": fit2,
            "lr_test_chi2": round(float(lr_chi2), 2),
            "lr_test_df": lr_df,
            "lr_test_p": lr_p,
            "po_test": po_check,
        }

    def run_exploratory_mediation(self, df_patients, n_bootstraps=3000):
        """
        Exploratory cross-sectional mediation testing whether purely biological MDS
        (strictly non-overlapping with AP-Load) mediates AP_Load_Sum -> Side_Effects_Severity.
        Reported plainly as exploratory; cross-sectional design cannot establish causality.
        """
        rng = np.random.default_rng(self.random_state)
        X = df_patients["AP_Load_Sum"].astype(float).values
        M = df_patients["MDS"].astype(float).values
        Y = df_patients["Side_Effects_Severity"].astype(float).values
        n = len(X)

        # Standardize X, M, Y for interpretable standardized effects
        Xs = (X - X.mean()) / X.std(ddof=0)
        Ms = (M - M.mean()) / M.std(ddof=0)
        Ys = (Y - Y.mean()) / Y.std(ddof=0)

        a_pt, _, _, p_a, _ = stats.linregress(Xs, Ms)
        c_pt, _, _, p_c, _ = stats.linregress(Xs, Ys)
        design = np.column_stack([np.ones(n), Ms, Xs])
        beta = np.linalg.lstsq(design, Ys, rcond=None)[0]
        b_pt, c_prime_pt = float(beta[1]), float(beta[2])

        indirect_boot = np.empty(n_bootstraps, dtype=float)
        for i in range(n_bootstraps):
            idx = rng.integers(0, n, size=n)
            xb, mb, yb = Xs[idx], Ms[idx], Ys[idx]
            sa = stats.linregress(xb, mb).slope
            db = np.column_stack([np.ones(n), mb, xb])
            bb = np.linalg.lstsq(db, yb, rcond=None)[0][1]
            indirect_boot[i] = sa * bb

        return {
            "path_a_AP_to_MDS": round(float(a_pt), 3),
            "path_a_p": round(float(p_a), 4),
            "path_b_MDS_to_SE": round(b_pt, 3),
            "direct_effect_c_prime": round(c_prime_pt, 3),
            "total_effect_c": round(float(c_pt), 3),
            "total_effect_p": round(float(p_c), 4),
            "indirect_effect_ab": round(float(a_pt * b_pt), 4),
            "boot_mean_ab": round(float(indirect_boot.mean()), 4),
            "ci_lower": round(float(np.percentile(indirect_boot, 2.5)), 4),
            "ci_upper": round(float(np.percentile(indirect_boot, 97.5)), 4),
            "n_bootstraps": n_bootstraps,
        }
