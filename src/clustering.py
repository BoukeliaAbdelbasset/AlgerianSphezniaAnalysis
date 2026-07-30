"""
Clustering Module for SphezniaAnalysis
=======================================
Implements K-means phenotyping, optimal cluster evaluation (Inertia, Silhouette, CH, DB),
500-iteration bootstrap stability analysis (ARI), Ward hierarchical cross-validation,
and 2D PCA ordination.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.utils import resample


class PhenotypeClustering:
    """
    Unsupervised biological stratification pipeline using K-means,
    bootstrap stability analysis, and hierarchical validation.
    """

    PHENOTYPE_NAMES = {
        'Inflammatory': 'Inflammatory (n=41)',
        'Chronic-Multimorbid': 'Chronic-Multimorbid (n=75)',
        'Emergent-Dyslipidemic': 'Emergent-Dyslipidemic (n=84)'
    }

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.evaluation_results = {}
        self.kmeans_model = None
        self.labels = None
        self.pca = PCA(n_components=2, random_state=random_state)
        self.pca_coords = None

    def evaluate_k_selection(self, X, k_range=range(2, 9), n_init=25):
        """
        Evaluates cluster counts k=2..8 using Inertia, Silhouette,
        Calinski-Harabasz, and Davies-Bouldin metrics.
        """
        results = []
        for k in k_range:
            km = KMeans(n_clusters=k, n_init=n_init, random_state=self.random_state)
            labels = km.fit_predict(X)

            inertia = km.inertia_
            sil = silhouette_score(X, labels)
            ch = calinski_harabasz_score(X, labels)
            db = davies_bouldin_score(X, labels)

            results.append({
                'k': k,
                'Inertia': inertia,
                'Silhouette': sil,
                'Calinski_Harabasz': ch,
                'Davies_Bouldin': db
            })

        self.evaluation_results = pd.DataFrame(results)
        return self.evaluation_results

    def fit_optimal_clusters(self, X, df_original, k=3, n_init=25):
        """
        Fits optimal K-means model (k=3), maps clusters to phenotypes,
        and computes 2D PCA coordinates.
        """
        self.kmeans_model = KMeans(n_clusters=k, n_init=n_init, random_state=self.random_state)
        raw_labels = self.kmeans_model.fit_predict(X)

        # Identify phenotypes by biological markers (CRP for Inflammatory, Glucose for Chronic, LDL for Dyslipidemic)
        df_temp = df_original.copy()
        df_temp['Raw_Cluster'] = raw_labels

        cluster_means = df_temp.groupby('Raw_Cluster')[['CRP', 'Glucose', 'LDL', 'Age']].mean()

        # Phenotype identification logic:
        # Inflammatory: Highest CRP
        inflam_id = cluster_means['CRP'].idxmax()

        # Remaining clusters
        remaining = [c for c in cluster_means.index if c != inflam_id]
        # Chronic-Multimorbid: Higher Age / Glucose among remaining
        chronic_id = remaining[np.argmax(cluster_means.loc[remaining, 'Glucose'])]

        # Emergent-Dyslipidemic: Remaining cluster
        dyslip_id = [c for c in remaining if c != chronic_id][0]

        mapping = {
            inflam_id: 'Inflammatory',
            chronic_id: 'Chronic-Multimorbid',
            dyslip_id: 'Emergent-Dyslipidemic'
        }

        phenotype_labels = [mapping[l] for l in raw_labels]
        self.labels = phenotype_labels

        # PCA Projection
        self.pca_coords = self.pca.fit_transform(X)

        df_res = df_original.copy()
        df_res['Cluster'] = phenotype_labels
        df_res['PC1'] = self.pca_coords[:, 0]
        df_res['PC2'] = self.pca_coords[:, 1]

        return df_res, self.kmeans_model

    def validate_stability(self, X, n_bootstraps=500, k=3):
        """
        Performs 500-iteration bootstrap resampling to measure ARI stability
        and Ward hierarchical clustering cross-check.
        """
        base_km = KMeans(n_clusters=k, n_init=25, random_state=self.random_state)
        base_labels = base_km.fit_predict(X)

        ari_scores = []
        n_samples = X.shape[0]

        for i in range(n_bootstraps):
            X_boot = resample(X, random_state=self.random_state + i)
            km_boot = KMeans(n_clusters=k, n_init=10, random_state=self.random_state + i)
            km_boot.fit(X_boot)

            pred_labels = km_boot.predict(X)
            ari = adjusted_rand_score(base_labels, pred_labels)
            ari_scores.append(ari)

        mean_ari = np.mean(ari_scores)
        ci_lower = np.percentile(ari_scores, 2.5)
        ci_upper = np.percentile(ari_scores, 97.5)

        # Ward Hierarchical Cross-Check
        ward = AgglomerativeClustering(n_clusters=k, linkage='ward')
        ward_labels = ward.fit_predict(X)
        ward_ari = adjusted_rand_score(base_labels, ward_labels)

        stability_summary = {
            'mean_bootstrap_ari': mean_ari,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'ward_ari': ward_ari,
            'n_bootstraps': n_bootstraps
        }

        return stability_summary
