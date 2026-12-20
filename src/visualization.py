"""
Publication-Grade Visualization Suite (Figures 1-6)
===================================================
Generates 6 high-resolution (300 DPI) figures directly from computed pipeline
outputs so every panel, z-score, p-value, and confidence interval matches the
manuscript text and tables verbatim.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


class PublicationVisualizer:
    """Generates Figures 1-6 for the revised manuscript."""

    PARTITION_ORDER = [
        "Inflammatory-Cardiometabolic",
        "Dysglycemic-Anemic",
        "Relatively Preserved / Low-Inflammatory",
    ]
    SHORT_LABELS = [
        "Inflammatory-\nCardiometabolic",
        "Dysglycemic-\nAnemic",
        "Relatively Preserved/\nLow-Inflam.",
    ]
    PALETTE = {
        "Inflammatory-Cardiometabolic": "#C0392B",
        "Dysglycemic-Anemic": "#1E8449",
        "Relatively Preserved / Low-Inflammatory": "#2471A3",
    }

    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        plt.rcParams.update({
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        })

    def plot_figure_1(self, eval_df, df_clustered, pca_summary, stability_res):
        """Figure 1: Model selection (with null permutation band), PCA ordination, and stability."""
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8), dpi=300)
        fig.suptitle(
            "Figure 1 | Exploratory unsupervised stratification of 200 schizophrenia patients (18 pure laboratory markers)",
            fontsize=12, fontweight="bold", y=0.98
        )

        # Panel a: Within-cluster inertia (Elbow)
        ax = axes[0, 0]
        ax.plot(eval_df["k"], eval_df["Inertia"], marker="o", color="#1E3A5F", lw=2)
        ax.axvline(3, color="#C0392B", ls="--", lw=1.3, alpha=0.85, label="Selected k = 3")
        ax.set_title("a  Within-cluster inertia (Elbow criterion)", loc="left", fontweight="bold")
        ax.set_xlabel("Number of partitions (k)")
        ax.set_ylabel("Within-cluster sum of squares")
        ax.set_xticks(eval_df["k"])
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)

        # Panel b: Silhouette vs Null Permutation Band
        ax = axes[0, 1]
        ax.plot(eval_df["k"], eval_df["Silhouette"], marker="o", color="#2471A3", lw=2, label="Observed silhouette")
        ax.plot(eval_df["k"], eval_df["Null_Silhouette_Mean"], marker="s", color="#7F8C8D", ls="--", lw=1.5, label="Null permutation mean (1,000×)")
        ax.fill_between(
            eval_df["k"],
            eval_df["Null_Silhouette_Mean"] - eval_df["Null_Silhouette_SD"],
            eval_df["Null_Silhouette_P95"],
            color="#BDC3C7", alpha=0.35, label="Null SD to 95th percentile"
        )
        ax.axvline(3, color="#C0392B", ls="--", lw=1.3, alpha=0.85)
        ax.set_title("b  Mean silhouette vs. column-permuted null", loc="left", fontweight="bold")
        ax.set_xlabel("Number of partitions (k)")
        ax.set_ylabel("Mean silhouette coefficient")
        ax.set_xticks(eval_df["k"])
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="upper right", fontsize=8)

        # Panel c: PCA Ordination (PC1 vs PC2)
        ax = axes[1, 0]
        pc1_var = pca_summary.loc[pca_summary["Component"] == "PC1", "Variance_Explained_Pct"].values[0]
        pc2_var = pca_summary.loc[pca_summary["Component"] == "PC2", "Variance_Explained_Pct"].values[0]
        for part in self.PARTITION_ORDER:
            sub = df_clustered[df_clustered["Partition"] == part]
            ax.scatter(
                sub["PC1"], sub["PC2"],
                c=self.PALETTE[part], label=f"{part} (n={len(sub)})",
                alpha=0.78, edgecolors="white", linewidth=0.5, s=42
            )
        ax.set_title("c  Continuous PCA ordination (18-biomarker space)", loc="left", fontweight="bold")
        ax.set_xlabel(f"PC1 ({pc1_var:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({pc2_var:.1f}% variance)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=True, facecolor="white", framealpha=0.85, fontsize=8, loc="upper right")

        # Panel d: Partition Sizes & Stability Summary
        ax = axes[1, 1]
        counts = [int((df_clustered["Partition"] == p).sum()) for p in self.PARTITION_ORDER]
        colors = [self.PALETTE[p] for p in self.PARTITION_ORDER]
        bars = ax.bar(range(3), counts, color=colors, width=0.58, edgecolor="#2C3E50", linewidth=0.8)
        for bar, cnt in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2, cnt + 2.0,
                f"n = {cnt}\n({cnt/len(df_clustered)*100:.1f}%)",
                ha="center", va="bottom", fontsize=9, fontweight="bold"
            )
        ax.set_xticks(range(3))
        ax.set_xticklabels(self.SHORT_LABELS)
        ax.set_ylim(0, max(counts) + 22)
        ax.set_ylabel("Number of patients")
        ax.set_title("d  Partition sizes & stability metrics (k = 3)", loc="left", fontweight="bold")
        sil_k3 = eval_df.loc[eval_df["k"] == 3, "Silhouette"].values[0]
        ch_k3 = eval_df.loc[eval_df["k"] == 3, "Calinski_Harabasz"].values[0]
        info = (
            f"Silhouette (k=3): {sil_k3:.3f}\n"
            f"Calinski–Harabasz: {ch_k3:.1f}\n"
            f"Bootstrap ARI (500×): {stability_res['mean_ari']:.2f} "
            f"(95% CI {stability_res['ci_lower']:.2f}–{stability_res['ci_upper']:.2f})\n"
            f"Ward agreement ARI: {stability_res['ward_ari']:.2f}"
        )
        ax.text(
            0.03, 0.96, info, transform=ax.transAxes, va="top", ha="left",
            fontsize=8.2, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9FA", edgecolor="#BDC3C7")
        )

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        out = os.path.join(self.output_dir, "fig1_clustering_model_selection.png")
        fig.savefig(out, dpi=300)
        plt.close(fig)
        return out

    def plot_figure_2(self, df_clustered, clustering_features, feature_labels):
        """Figure 2: Feature-wise z-score heatmap of the 18 clustering biomarkers across partitions."""
        # Compute standardized z-scores on raw-scale cleaned biomarkers relative to full cohort mean
        z_df = pd.DataFrame(index=df_clustered.index)
        for col in clustering_features:
            s = df_clustered[col].astype(float)
            z_df[col] = (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1.0)
        z_df["Partition"] = df_clustered["Partition"].values
        means = z_df.groupby("Partition")[clustering_features].mean().loc[self.PARTITION_ORDER].T
        means.index = [feature_labels.get(c, c) for c in means.index]
        means.columns = ["Inflammatory-\nCardiometabolic", "Dysglycemic-\nAnemic", "Relatively Preserved/\nLow-Inflam."]

        fig, ax = plt.subplots(figsize=(7.8, 8.6), dpi=300)
        sns.heatmap(
            means, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0,
            vmin=-1.2, vmax=1.2, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Standardized mean (z-score relative to cohort)"},
            ax=ax, annot_kws={"size": 9}
        )
        ax.set_title(
            "Figure 2 | Biomarker z-score profiles across the three exploratory partitions\n(18 pure laboratory clustering inputs)",
            fontsize=11, fontweight="bold", pad=12
        )
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=0)
        plt.tight_layout()
        out = os.path.join(self.output_dir, "fig2_heatmap_signatures.png")
        fig.savefig(out, dpi=300)
        plt.close(fig)
        return out, means

    def plot_figure_3(self, df_clustered, kw_labs_df, feature_labels):
        """Figure 3: Top 8 discriminating biomarkers across partitions (all P_FDR < 0.001)."""
        top8 = kw_labs_df[kw_labs_df["P_FDR"] < 0.001].head(8)["Feature"].tolist()
        fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.8), dpi=300)
        fig.suptitle(
            "Figure 3 | Top eight discriminating laboratory biomarkers across exploratory partitions (all P_FDR < 0.001)",
            fontsize=11.5, fontweight="bold", y=0.98
        )

        for idx, feat in enumerate(top8):
            ax = axes[idx // 4, idx % 4]
            data_groups = [df_clustered[df_clustered["Partition"] == p][feat].values for p in self.PARTITION_ORDER]
            bp = ax.boxplot(
                data_groups, patch_artist=True, widths=0.52,
                showfliers=False,
                medianprops=dict(color="#111111", lw=1.6),
                whiskerprops=dict(color="#555555", lw=1.0),
                capprops=dict(color="#555555", lw=1.0),
            )
            for patch, part in zip(bp["boxes"], self.PARTITION_ORDER):
                patch.set_facecolor(self.PALETTE[part])
                patch.set_alpha(0.75)

            rng = np.random.default_rng(42 + idx)
            for pos, vals in enumerate(data_groups, start=1):
                jitter = rng.normal(0, 0.06, size=len(vals))
                ax.scatter(pos + jitter, vals, color="#2C3E50", alpha=0.35, s=10, zorder=3)

            ax.set_xticks([1, 2, 3])
            ax.set_xticklabels(["Inflam.", "DysG.", "Pres./Low"], fontsize=8.5)
            h_val = kw_labs_df.loc[kw_labs_df["Feature"] == feat, "H_Statistic"].values[0]
            ax.set_title(f"{feature_labels.get(feat, feat)}\n(H = {h_val:.1f}, P_FDR < 0.001)", fontsize=9, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        out = os.path.join(self.output_dir, "fig3_discrim_biomarkers.png")
        fig.savefig(out, dpi=300)
        plt.close(fig)
        return out, top8

    def plot_figure_4(self, df_clustered):
        """Figure 4: Pharmacological landscape across exploratory partitions."""
        fig = plt.figure(figsize=(11.5, 8.2), dpi=300)
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.38, wspace=0.28)
        fig.suptitle(
            "Figure 5 | Pharmacological treatment patterns across the three exploratory partitions",
            fontsize=12, fontweight="bold", y=0.98
        )

        # Panel a: Polypharmacy count distribution
        ax1 = fig.add_subplot(gs[0, 0])
        data_poly = [df_clustered[df_clustered["Partition"] == p]["Polypharmacy_Count"].values for p in self.PARTITION_ORDER]
        parts = ax1.violinplot(data_poly, showmeans=True, showmedians=True)
        for pc, part in zip(parts["bodies"], self.PARTITION_ORDER):
            pc.set_facecolor(self.PALETTE[part])
            pc.set_alpha(0.70)
        ax1.set_xticks([1, 2, 3])
        ax1.set_xticklabels(self.SHORT_LABELS, fontsize=8.5)
        ax1.set_ylabel("Concomitant medications (n)")
        ax1.set_title("a  Total polypharmacy count", loc="left", fontweight="bold")
        ax1.grid(axis="y", alpha=0.25)

        # Panel b: Metabolic comedication & CYP3A4 inducer prevalence
        ax2 = fig.add_subplot(gs[0, 1])
        x = np.arange(3)
        w = 0.25
        met_pct = [df_clustered[df_clustered["Partition"] == p]["Metformin_Flag"].mean() * 100 for p in self.PARTITION_ORDER]
        htn_pct = [df_clustered[df_clustered["Partition"] == p]["Antihypertensive_Flag"].mean() * 100 for p in self.PARTITION_ORDER]
        cbz_pct = [df_clustered[df_clustered["Partition"] == p]["Carbamazepine_Flag"].mean() * 100 for p in self.PARTITION_ORDER]
        ax2.bar(x - w, met_pct, width=w, color="#5B2C6F", label="Metformin (Glucophage)")
        ax2.bar(x, htn_pct, width=w, color="#D35400", label="Irbesartan/HCTZ (Coaprovel)")
        ax2.bar(x + w, cbz_pct, width=w, color="#1F618D", label="Carbamazepine (CYP3A4 inducer)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(self.SHORT_LABELS, fontsize=8.5)
        ax2.set_ylabel("Prevalence (%)")
        ax2.set_ylim(0, max(cbz_pct + met_pct + htn_pct) + 12)
        ax2.set_title("b  Metabolic comedications & CYP3A4 inducer", loc="left", fontweight="bold")
        ax2.legend(frameon=False, fontsize=8, loc="upper right")
        ax2.grid(axis="y", alpha=0.25)

        # Panel c: Top-10 medication prevalence heatmap
        ax3 = fig.add_subplot(gs[1, :])
        tcols = [f"Treatment_{i}" for i in range(1, 7)]
        all_meds = []
        for c in tcols:
            all_meds.extend(df_clustered[c].dropna().astype(str).str.strip().tolist())
        top10_meds = pd.Series(all_meds).value_counts().head(10).index.tolist()
        med_label_map = {
            "Nozinan": "Levomepromazine (Nozinan)",
            "Risperidon": "Risperidone (Risperidon)",
            "Tegretol": "Carbamazepine (Tegretol)",
            "Coaprovel": "Irbesartan/HCTZ (Coaprovel)",
            "Abilify": "Aripiprazole (Abilify)",
            "Olanzapine": "Olanzapine",
            "Glucophage": "Metformin (Glucophage)",
            "Haldol": "Haloperidol (Haldol)",
            "Largactil": "Chlorpromazine (Largactil)",
            "Solian": "Amisulpride (Solian)",
            "Gardinal": "Phenobarbital (Gardinal)",
        }
        heat_data = []
        for med in top10_meds:
            row_vals = []
            for p in self.PARTITION_ORDER:
                sub = df_clustered[df_clustered["Partition"] == p][tcols]
                has_med = sub.apply(lambda r: med in [str(v).strip() for v in r.dropna()], axis=1).mean() * 100
                row_vals.append(round(has_med, 1))
            heat_data.append(row_vals)
        heat_df = pd.DataFrame(
            heat_data,
            index=[med_label_map.get(m, m) for m in top10_meds],
            columns=["Inflammatory-Cardiometabolic", "Dysglycemic-Anemic", "Relatively Preserved / Low-Inflammatory"],
        )
        sns.heatmap(
            heat_df, annot=True, fmt=".1f", cmap="YlGnBu",
            linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Prevalence within partition (%)"}, ax=ax3, annot_kws={"size": 9}
        )
        ax3.set_title("c  Prevalence (%) of the 10 most frequently prescribed medications by partition", loc="left", fontweight="bold")
        ax3.tick_params(axis="x", rotation=0)

        out = os.path.join(self.output_dir, "fig5_pharmacological_landscape.png")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out

    def plot_figure_5(self, df_clustered, kw_ext_df):
        """Figure 5: External validation — MDS/AMBI-r, clinician-rated side effects, and comorbidities."""
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), dpi=300)
        fig.suptitle(
            "Figure 4 | Held-out external clinical validation across the three exploratory partitions",
            fontsize=11.5, fontweight="bold", y=0.99
        )

        # Panel a: MDS (purely biological metabolic dysregulation score)
        ax = axes[0]
        data_mds = [df_clustered[df_clustered["Partition"] == p]["MDS"].values for p in self.PARTITION_ORDER]
        bp = ax.boxplot(data_mds, patch_artist=True, widths=0.5, showfliers=False, medianprops=dict(color="#111111", lw=1.6))
        for patch, part in zip(bp["boxes"], self.PARTITION_ORDER):
            patch.set_facecolor(self.PALETTE[part])
            patch.set_alpha(0.75)
        h_mds = kw_ext_df.loc[kw_ext_df["Feature"] == "MDS", "H_Statistic"].values[0]
        p_mds = kw_ext_df.loc[kw_ext_df["Feature"] == "MDS", "P_FDR"].values[0]
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(self.SHORT_LABELS, fontsize=8)
        ax.set_ylabel("Metabolic Dysregulation Score (z)")
        ax.set_title(f"a  Biological MDS\n(H = {h_mds:.1f}, P_FDR = {p_mds:.1e})", loc="left", fontweight="bold", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)

        # Panel b: Clinician-rated side-effect severity (0-5)
        ax = axes[1]
        data_se = [df_clustered[df_clustered["Partition"] == p]["Side_Effects_Severity"].values for p in self.PARTITION_ORDER]
        bp = ax.boxplot(data_se, patch_artist=True, widths=0.5, showfliers=False, medianprops=dict(color="#111111", lw=1.6))
        for patch, part in zip(bp["boxes"], self.PARTITION_ORDER):
            patch.set_facecolor(self.PALETTE[part])
            patch.set_alpha(0.75)
        rng = np.random.default_rng(7)
        for pos, vals in enumerate(data_se, start=1):
            ax.scatter(pos + rng.normal(0, 0.06, len(vals)), vals, color="#2C3E50", alpha=0.35, s=12, zorder=3)
        h_se = kw_ext_df.loc[kw_ext_df["Feature"] == "Side_Effects_Severity", "H_Statistic"].values[0]
        p_se = kw_ext_df.loc[kw_ext_df["Feature"] == "Side_Effects_Severity", "P_FDR"].values[0]
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(self.SHORT_LABELS, fontsize=8)
        ax.set_ylabel("Clinician-rated side-effect severity (0–5)")
        ax.set_title(f"b  Side-effect severity\n(H = {h_se:.1f}, P_FDR = {p_se:.1e})", loc="left", fontweight="bold", fontsize=9.5)
        ax.grid(axis="y", alpha=0.25)

        # Panel c: Cardiometabolic & psychiatric comorbidity prevalence
        ax = axes[2]
        x = np.arange(3)
        w = 0.2
        cvd_p = [df_clustered[df_clustered["Partition"] == p]["CVD_Bin"].mean() * 100 for p in self.PARTITION_ORDER]
        dm_p = [df_clustered[df_clustered["Partition"] == p]["Diabetes_Bin"].mean() * 100 for p in self.PARTITION_ORDER]
        dep_p = [df_clustered[df_clustered["Partition"] == p]["Depressive_Bin"].mean() * 100 for p in self.PARTITION_ORDER]
        sui_p = [df_clustered[df_clustered["Partition"] == p]["Suicide_Attempt_Bin"].mean() * 100 for p in self.PARTITION_ORDER]
        ax.bar(x - 1.5 * w, cvd_p, width=w, color="#C0392B", label="CVD")
        ax.bar(x - 0.5 * w, dm_p, width=w, color="#1E8449", label="Diabetes")
        ax.bar(x + 0.5 * w, dep_p, width=w, color="#D4AC0D", label="Depression")
        ax.bar(x + 1.5 * w, sui_p, width=w, color="#6C3483", label="Suicide attempt")
        ax.set_xticks(x)
        ax.set_xticklabels(self.SHORT_LABELS, fontsize=8)
        ax.set_ylabel("Prevalence (%)")
        ax.set_ylim(0, 68)
        ax.set_title("c  Somatic & psychiatric comorbidities", loc="left", fontweight="bold", fontsize=9.5)
        ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper right")
        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out = os.path.join(self.output_dir, "fig4_external_validation.png")
        fig.savefig(out, dpi=300)
        plt.close(fig)
        return out

    def plot_figure_6(self, ml_res, ord_res, feature_labels, firth_ge4_df=None):
        """Figure 6: Cross-sectional concurrent discrimination & primary Firth severe (>=4) regression."""
        fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.0), dpi=300)
        fig.suptitle(
            "Figure 6 | Cross-sectional concurrent discrimination and primary Firth-penalized regression of severe side effects (≥4)",
            fontsize=11.0, fontweight="bold", y=0.99
        )

        # Panel a: 5-fold CV ROC curves (GB vs L2 Logistic)
        ax = axes[0]
        gb = ml_res["GradientBoosting"]
        lr = ml_res["L2_Logistic"]
        ax.plot(gb["mean_fpr"], gb["mean_tpr"], color="#C0392B", lw=2.2, label=f"Gradient Boosting (AUC = {gb['mean_cv_auc']:.3f} ± {gb['sd_cv_auc']:.3f})")
        ax.plot(lr["mean_fpr"], lr["mean_tpr"], color="#2471A3", lw=2.0, ls="--", label=f"L2 Logistic Reg. (AUC = {lr['mean_cv_auc']:.3f} ± {lr['sd_cv_auc']:.3f})")
        ax.plot([0, 1], [0, 1], color="#7F8C8D", ls=":", lw=1.2)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("a  Concurrent concordance (5-fold CV)", loc="left", fontweight="bold", fontsize=9.5)
        ax.legend(frameon=False, loc="lower right", fontsize=7.8)
        ax.grid(alpha=0.25)

        # Panel b: Top 8 out-of-fold permutation importances (Gradient Boosting)
        ax = axes[1]
        imp = gb["importance_df"].head(8).iloc[::-1]
        labels = [feature_labels.get(f, f).split(" (")[0] for f in imp["Feature"]]
        ax.barh(labels, imp["OOF_Perm_Delta_AUC"], xerr=imp["OOF_Perm_SD"], color="#2E86C1", alpha=0.85, capsize=3)
        ax.axvline(0, color="#333333", lw=0.8)
        ax.set_xlabel("Out-of-fold permutation ΔAUC")
        ax.set_title("b  Out-of-fold feature importance", loc="left", fontweight="bold", fontsize=9.5)
        ax.grid(axis="x", alpha=0.25)

        # Panel c: Primary Table 6 Firth-Penalized Severe (>=4) Forest Plot (exact PPL 95% CIs)
        ax = axes[2]
        pretty_map = {
            "log_GGT": "log(GGT) (per SD)",
            "log_CRP": "log(CRP) (per SD)",
            "Polypharmacy_Count": "Polypharmacy count (per SD)",
            "Platelets_clean": "Platelets (cleaned, per SD)\n[null post-CTCAE: OR 0.90–1.07]",
            "Age_of_Pathology_Onset": "Age at onset (per SD)",
        }
        if firth_ge4_df is not None and len(firth_ge4_df) > 0:
            order = ["Age_of_Pathology_Onset", "Platelets_clean", "Polypharmacy_Count", "log_CRP", "log_GGT"]
            df_plot = firth_ge4_df.set_index("Predictor").loc[order].reset_index()
            y_pos = np.arange(len(df_plot))
            colors = ["#C0392B" if p < 0.05 else "#566573" for p in df_plot["PLR_p_value"]]
            ax.axvline(1.0, color="#7F8C8D", ls="--", lw=1.2)
            for idx, (_, row) in enumerate(df_plot.iterrows()):
                or_v, lo, hi = row["Firth_OR"], row["PPL_CI_Low"], row["PPL_CI_High"]
                ax.errorbar(
                    or_v, idx,
                    xerr=[[or_v - lo], [hi - or_v]],
                    fmt="o", color=colors[idx], capsize=3.5, lw=1.8, markersize=6.0
                )
            ax.set_yticks(y_pos)
            ax.set_yticklabels([pretty_map.get(p, p) for p in df_plot["Predictor"]], fontsize=8.0)
            ax.set_xscale("log")
            ax.set_xlabel("Firth Adjusted OR (PPL 95% CI, log scale)")
            ax.set_title("c  Primary Firth severe (≥4) model (Table 6)", loc="left", fontweight="bold", fontsize=9.5)
            ax.grid(axis="x", alpha=0.25)
        else:
            m2 = ord_res["model2_df"].iloc[::-1]
            y_pos = np.arange(len(m2))
            colors = ["#C0392B" if p < 0.05 else "#566573" for p in m2["P_Value"]]
            ax.axvline(1.0, color="#7F8C8D", ls="--", lw=1.2)
            for idx, (_, row) in enumerate(m2.iterrows()):
                ax.errorbar(row["Odds_Ratio"], idx, xerr=[[row["Odds_Ratio"] - row["CI_Lower"]], [row["CI_Upper"] - row["Odds_Ratio"]]], fmt="o", color=colors[idx], capsize=3, lw=1.6, markersize=5.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(m2["Predictor"], fontsize=8.2)
            ax.set_xscale("log")
            ax.set_xlabel("Adjusted Odds Ratio (95% CI, log scale)")
            ax.set_title("c  Multivariable regression", loc="left", fontweight="bold", fontsize=9.5)
            ax.grid(axis="x", alpha=0.25)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out = os.path.join(self.output_dir, "fig6_discrimination_ordinal_regression.png")
        fig.savefig(out, dpi=300)
        plt.close(fig)
        return out
