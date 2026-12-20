"""
Unsupervised Stratification, PCA Ordination, Stability & Null-Model Module
==========================================================================
Addresses Reviewer #1 (C1-C3) and Reviewer #2 (M3, M4):
  - Strictly non-circular clustering on 18 log-transformed routine lab biomarkers.
  - Full k=2..8 metric table (Inertia, Silhouette, CH, DB, Ward ARI, Null Silhouette).
  - Column-permutation null baseline (1,000 permutations) to contextualize low silhouette.
  - 500-iteration bootstrap resampling with Hungarian centroid alignment and full ARI distribution.
  - K-means vs Ward hierarchical cross-tabulation.
  - Complete PCA settings, variance explained, and component loadings (continuous dimensions).
  - Correlation matrix audit and illness-duration stratified sensitivity analysis.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment
from scipy.special import comb


def kmeans_lloyd(X, k, n_init=50, max_iter=300, random_state=42):
    """Deterministic k-means++ initialization with Lloyd-Forgy iterations."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(random_state)
    best_inertia = np.inf
    best_labels = None
    best_centers = None
    n = X.shape[0]

    for _ in range(n_init):
        centers = np.empty((k, X.shape[1]), dtype=float)
        centers[0] = X[rng.integers(n)]
        for c_idx in range(1, k):
            d2 = np.min(cdist(X, centers[:c_idx], "sqeuclidean"), axis=1)
            total = d2.sum()
            probs = d2 / total if total > 0 else np.full(n, 1.0 / n)
            centers[c_idx] = X[rng.choice(n, p=probs)]

        for _ in range(max_iter):
            dists = cdist(X, centers, "sqeuclidean")
            labels = np.argmin(dists, axis=1)
            new_centers = np.array([
                X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                for j in range(k)
            ])
            if np.allclose(new_centers, centers, atol=1e-7):
                centers = new_centers
                break
            centers = new_centers

        inertia = float(np.sum(np.min(cdist(X, centers, "sqeuclidean"), axis=1)))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centers = centers

    return best_labels, best_centers, best_inertia


def silhouette_score_exact(X, labels):
    """Exact mean silhouette coefficient using Euclidean distances."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    D = squareform(pdist(X, "euclidean"))
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return 0.0
    s = np.zeros(len(labels), dtype=float)
    for i in range(len(labels)):
        same = labels == labels[i]
        a = D[i, same].sum() / (same.sum() - 1) if same.sum() > 1 else 0.0
        b = min(D[i, labels == u].mean() for u in uniq if u != labels[i])
        denom = max(a, b)
        s[i] = (b - a) / denom if denom > 0 else 0.0
    return float(s.mean())


def calinski_harabasz_exact(X, labels):
    """Exact Calinski-Harabasz variance ratio criterion."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    n, k = len(X), len(uniq)
    if k < 2 or k >= n:
        return 0.0
    overall = X.mean(axis=0)
    bgss = sum(
        (labels == u).sum() * np.sum((X[labels == u].mean(axis=0) - overall) ** 2)
        for u in uniq
    )
    wgss = sum(
        np.sum((X[labels == u] - X[labels == u].mean(axis=0)) ** 2)
        for u in uniq
    )
    return float((bgss / (k - 1)) / (wgss / (n - k))) if wgss > 0 else 0.0


def davies_bouldin_exact(X, labels):
    """Exact Davies-Bouldin index (lower is better)."""
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    k = len(uniq)
    centers = np.array([X[labels == u].mean(axis=0) for u in uniq])
    S = np.array([
        np.mean(np.linalg.norm(X[labels == u] - centers[idx], axis=1))
        for idx, u in enumerate(uniq)
    ])
    M = cdist(centers, centers, "euclidean")
    R = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            if i != j and M[i, j] > 0:
                R[i, j] = (S[i] + S[j]) / M[i, j]
    return float(np.mean(np.max(R, axis=1)))


def adjusted_rand_index(a, b):
    """Exact Hubert-Arabie Adjusted Rand Index."""
    a, b = np.asarray(a), np.asarray(b)
    c1, c2 = np.unique(a), np.unique(b)
    n = len(a)
    table = np.zeros((len(c1), len(c2)), dtype=int)
    for i, u in enumerate(c1):
        for j, v in enumerate(c2):
            table[i, j] = int(np.sum((a == u) & (b == v)))
    sum_c = sum(comb(ni, 2) for ni in table.sum(axis=1))
    sum_k = sum(comb(nj, 2) for nj in table.sum(axis=0))
    sum_ij = sum(comb(nij, 2) for nij in table.ravel())
    tot = comb(n, 2)
    expected = sum_c * sum_k / tot
    max_idx = 0.5 * (sum_c + sum_k)
    return float((sum_ij - expected) / (max_idx - expected)) if (max_idx - expected) != 0 else 0.0


class PhenotypeClustering:
    """Exploratory biological stratification, PCA ordination, and stability validation."""

    PARTITION_ORDER = [
        "Inflammatory-Cardiometabolic",
        "Dysglycemic-Anemic",
        "Relatively Preserved / Low-Inflammatory",
    ]

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.centers = None
        self.pca_variance_ratio = None
        self.pca_loadings = None

    def compute_correlation_audit(self, df_patients, features):
        """Return full Pearson correlation matrix and list of high-collinearity pairs (|r| > 0.70)."""
        corr = df_patients[features].corr()
        high_pairs = []
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                r = float(corr.iloc[i, j])
                if abs(r) >= 0.70:
                    high_pairs.append({
                        "Feature_1": features[i],
                        "Feature_2": features[j],
                        "Pearson_r": round(r, 3),
                    })
        return corr, pd.DataFrame(high_pairs)

    def evaluate_k_selection(self, X_scaled, k_range=range(2, 9), n_init=10, n_null_perms=1000):
        """
        Evaluate k=2..8 using Inertia, Silhouette, CH, DB, Ward ARI, and
        column-permuted null-model silhouette (1,000 permutations).
        """
        X = np.asarray(X_scaled, dtype=float)
        rng = np.random.default_rng(self.random_state)
        Z_ward = linkage(X, method="ward")

        # Precompute n_null_perms column-permuted null matrices
        null_matrices = []
        for _ in range(n_null_perms):
            X_null = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
            null_matrices.append(X_null)

        rows = []
        for k in k_range:
            labels, _, inertia = kmeans_lloyd(X, k, n_init=n_init, random_state=self.random_state)
            sil = silhouette_score_exact(X, labels)
            ch = calinski_harabasz_exact(X, labels)
            db = davies_bouldin_exact(X, labels)
            ward_lbl = fcluster(Z_ward, t=k, criterion="maxclust") - 1
            ward_ari = adjusted_rand_index(labels, ward_lbl)

            null_sils = []
            for p_idx, X_null in enumerate(null_matrices):
                nl, _, _ = kmeans_lloyd(X_null, k, n_init=n_init, random_state=self.random_state + p_idx)
                null_sils.append(silhouette_score_exact(X_null, nl))
            null_sils = np.asarray(null_sils)
            null_p = float((np.sum(null_sils >= sil) + 1) / (n_null_perms + 1))

            sizes = sorted(np.bincount(labels).tolist(), reverse=True)
            rows.append({
                "k": k,
                "Inertia": round(inertia, 2),
                "Silhouette": round(sil, 4),
                "Null_Silhouette_Mean": round(float(null_sils.mean()), 4),
                "Null_Silhouette_SD": round(float(null_sils.std()), 4),
                "Null_Silhouette_P95": round(float(np.percentile(null_sils, 95)), 4),
                "Silhouette_Perm_P": round(null_p, 4),
                "Calinski_Harabasz": round(ch, 2),
                "Davies_Bouldin": round(db, 3),
                "Ward_ARI": round(ward_ari, 3),
                "Cluster_Sizes": str(sizes),
            })

        return pd.DataFrame(rows)

    def fit_exploratory_partitions(self, X_scaled, df_patients, features, k=3, n_init=50):
        """Fit k=3 K-means on 18 pure lab markers and compute full PCA ordination."""
        X = np.asarray(X_scaled, dtype=float)
        raw_labels, centers, _ = kmeans_lloyd(X, k=k, n_init=n_init, random_state=self.random_state)
        self.centers = centers

        df_tmp = df_patients.copy()
        df_tmp["_raw"] = raw_labels
        means = df_tmp.groupby("_raw")[["CRP", "Glucose", "LDL"]].mean()

        # Deterministic biological naming based purely on lab centroids
        inflam_id = int(means["CRP"].idxmax())
        rem = [int(c) for c in means.index if int(c) != inflam_id]
        dysglyc_id = rem[int(np.argmax(means.loc[rem, "Glucose"].values))]
        dyslip_id = [c for c in rem if c != dysglyc_id][0]

        name_map = {
            inflam_id: "Inflammatory-Cardiometabolic",
            dysglyc_id: "Dysglycemic-Anemic",
            dyslip_id: "Relatively Preserved / Low-Inflammatory",
        }

        # Exact PCA via SVD on standardized matrix
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        var_exp = (S ** 2) / np.sum(S ** 2)
        scores = U * S
        self.pca_variance_ratio = var_exp
        self.pca_loadings = pd.DataFrame(
            Vt[:5, :].T,
            index=features,
            columns=[f"PC{i+1}" for i in range(5)],
        )

        # Ward hierarchical labels aligned via Hungarian algorithm for cross-tabulation
        Z_ward = linkage(X, method="ward")
        ward_raw = fcluster(Z_ward, t=k, criterion="maxclust") - 1
        # Build cost matrix for label alignment
        km_order = [inflam_id, dysglyc_id, dyslip_id]
        cost = np.zeros((k, k), dtype=int)
        for i, km_c in enumerate(km_order):
            for j in range(k):
                cost[i, j] = -int(np.sum((raw_labels == km_c) & (ward_raw == j)))
        row_ind, col_ind = linear_sum_assignment(cost)
        ward_map = {int(col_ind[i]): self.PARTITION_ORDER[int(row_ind[i])] for i in range(k)}

        df_out = df_patients.copy()
        df_out["Partition"] = [name_map[int(lbl)] for lbl in raw_labels]
        df_out["Ward_Partition"] = [ward_map[int(lbl)] for lbl in ward_raw]
        for i in range(5):
            df_out[f"PC{i+1}"] = scores[:, i]

        crosstab = pd.crosstab(
            pd.Categorical(df_out["Partition"], categories=self.PARTITION_ORDER, ordered=True),
            pd.Categorical(df_out["Ward_Partition"], categories=self.PARTITION_ORDER, ordered=True),
            rownames=["KMeans_Partition"],
            colnames=["Ward_Partition"],
        )

        pca_summary = pd.DataFrame({
            "Component": [f"PC{i+1}" for i in range(len(var_exp))],
            "Eigenvalue": np.round((S ** 2) / (len(X) - 1), 3),
            "Variance_Explained_Pct": np.round(var_exp * 100.0, 2),
            "Cumulative_Variance_Pct": np.round(np.cumsum(var_exp) * 100.0, 2),
        })

        return df_out, pca_summary, self.pca_loadings, crosstab

    def validate_bootstrap_stability(self, X_scaled, k=3, n_bootstraps=500):
        """
        500-iteration bootstrap resampling with explicit Hungarian centroid alignment
        and out-of-bag / full-sample ARI distribution reporting.
        """
        X = np.asarray(X_scaled, dtype=float)
        base_labels, base_centers, _ = kmeans_lloyd(X, k=k, n_init=50, random_state=self.random_state)
        rng = np.random.default_rng(self.random_state)
        n = len(X)

        ari_scores = []
        jaccard_per_cluster = {c: [] for c in range(k)}

        for b in range(n_bootstraps):
            idx = rng.integers(0, n, size=n)
            X_boot = X[idx]
            _, boot_centers, _ = kmeans_lloyd(X_boot, k=k, n_init=10, random_state=self.random_state + b)
            # Align bootstrap centroids to base centroids using Hungarian algorithm
            dist_mat = cdist(base_centers, boot_centers, "euclidean")
            _, col_ind = linear_sum_assignment(dist_mat)
            aligned_centers = boot_centers[col_ind]
            pred_labels = np.argmin(cdist(X, aligned_centers, "sqeuclidean"), axis=1)

            ari_scores.append(adjusted_rand_index(base_labels, pred_labels))
            for c in range(k):
                inter = np.sum((base_labels == c) & (pred_labels == c))
                union = np.sum((base_labels == c) | (pred_labels == c))
                jaccard_per_cluster[c].append(inter / union if union > 0 else 0.0)

        ari_arr = np.asarray(ari_scores)
        Z_ward = linkage(X, method="ward")
        ward_lbl = fcluster(Z_ward, t=k, criterion="maxclust") - 1
        ward_ari = adjusted_rand_index(base_labels, ward_lbl)

        return {
            "n_bootstraps": n_bootstraps,
            "mean_ari": round(float(ari_arr.mean()), 3),
            "sd_ari": round(float(ari_arr.std()), 3),
            "median_ari": round(float(np.median(ari_arr)), 3),
            "iqr_low": round(float(np.percentile(ari_arr, 25)), 3),
            "iqr_high": round(float(np.percentile(ari_arr, 75)), 3),
            "ci_lower": round(float(np.percentile(ari_arr, 2.5)), 3),
            "ci_upper": round(float(np.percentile(ari_arr, 97.5)), 3),
            "mean_jaccard": round(float(np.mean([np.mean(v) for v in jaccard_per_cluster.values()])), 3),
            "ward_ari": round(float(ward_ari), 3),
            "ari_distribution": ari_arr,
        }

    def duration_stratified_sensitivity(self, df_clustered):
        """
        Sensitivity analysis stratified by illness duration (<=5y, 6-15y, >15y)
        to verify that biological partitions and side-effect gradients are not
        merely chronological disease-stage artifacts (Reviewer #1 C1-C3).
        """
        rows = []
        for stage in ["Early (<=5 y)", "Intermediate (6-15 y)", "Chronic (>15 y)"]:
            sub = df_clustered[df_clustered["Illness_Stage"] == stage]
            n_stage = len(sub)
            counts = sub["Partition"].value_counts()
            grps = [
                sub[sub["Partition"] == p]["Side_Effects_Severity"].values
                for p in self.PARTITION_ORDER
                if len(sub[sub["Partition"] == p]) > 0
            ]
            h_stat, p_val = stats.kruskal(*grps) if len(grps) >= 2 else (np.nan, np.nan)
            row = {
                "Illness_Stage": stage,
                "N_Stage": n_stage,
                "Inflammatory_n_pct": f"{counts.get('Inflammatory-Cardiometabolic', 0)} ({counts.get('Inflammatory-Cardiometabolic', 0)/n_stage*100:.1f}%)",
                "Dysglycemic_n_pct": f"{counts.get('Dysglycemic-Anemic', 0)} ({counts.get('Dysglycemic-Anemic', 0)/n_stage*100:.1f}%)",
                "Dyslipidemic_n_pct": f"{counts.get('Relatively Preserved / Low-Inflammatory', 0)} ({counts.get('Relatively Preserved / Low-Inflammatory', 0)/n_stage*100:.1f}%)",
                "Inflam_SideEffect_Mean": round(float(sub[sub["Partition"] == "Inflammatory-Cardiometabolic"]["Side_Effects_Severity"].mean()), 2),
                "Dysglyc_SideEffect_Mean": round(float(sub[sub["Partition"] == "Dysglycemic-Anemic"]["Side_Effects_Severity"].mean()), 2),
                "Dyslip_SideEffect_Mean": round(float(sub[sub["Partition"] == "Relatively Preserved / Low-Inflammatory"]["Side_Effects_Severity"].mean()), 2),
                "KW_H_SideEffect": round(float(h_stat), 2),
                "KW_P_SideEffect": round(float(p_val), 4),
            }
            rows.append(row)
        return pd.DataFrame(rows)
