# Harsha Vardhini Periyasswami | 002904647
# Figures for the presentation and report.

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.stats import pointbiserialr

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ALL7 = ["HbA1c", "SBP", "DBP", "BMI", "Waist", "TotalChol", "HDL"]
cc = pd.read_csv(OUT / "cohort_diabetes_htn.csv").dropna(subset=ALL7)
X = StandardScaler().fit_transform(cc[ALL7])
lab = KMeans(n_clusters=2, n_init=20, random_state=42).fit_predict(X)

# which features match the cluster label
rs = {f: pointbiserialr(lab, cc[f]).correlation for f in ALL7}
order = sorted(rs, key=lambda k: abs(rs[k]))
colors = ["#c0392b" if k in ("BMI", "Waist") else "#2980b9" for k in order]
plt.figure(figsize=(8, 4.5))
plt.barh(order, [rs[k] for k in order], color=colors)
plt.axvline(0, color="black", lw=0.8)
plt.xlabel("Correlation with K-means group (K=2)")
plt.title("Which features match the two groups")
plt.tight_layout()
plt.savefig(FIG / "09_feature_label_correlation.png", dpi=160)
plt.close()

# feature removal
cross = pd.read_csv(OUT / "cross_featureset_ari.csv")
sets = ["all7", "body_only", "no_BMI", "no_Waist", "metabolic_no_body", "glycemic_bp_only"]
labels = ["All 7", "BMI + waist", "No BMI", "No waist", "No BMI/waist", "HbA1c + BP"]
sub = cross.set_index("vs_all7_kmeans_K2").loc[sets]
plt.figure(figsize=(8, 4.5))
plt.bar(labels, sub["ARI_vs_baseline"],
        color=["#27ae60", "#c0392b", "#7f8c8d", "#7f8c8d", "#2980b9", "#2980b9"])
plt.xticks(rotation=20, ha="right")
plt.ylabel("ARI vs 7-feature groups")
plt.ylim(0, 1.05)
plt.title("K-means (K=2) on different feature sets")
for i, v in enumerate(sub["ARI_vs_baseline"]):
    plt.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(FIG / "10_feature_removal_ari.png", dpi=160)
plt.close()

# K-means vs other methods
agree = pd.read_csv(OUT / "algorithm_agreement_ari.csv")
row = agree[agree["K"] == 2].iloc[0]
vals = [row["ARI_km_hier"], row["ARI_km_gmm"]]
plt.figure(figsize=(6, 4))
plt.bar(["K-means vs\nHierarchical", "K-means vs\nGMM"], vals, color=["#8e44ad", "#d35400"])
plt.ylim(0, 1)
plt.ylabel("ARI")
plt.title("Agreement between algorithms (K=2)")
for i, v in enumerate(vals):
    plt.text(i, v + 0.03, f"{v:.2f}", ha="center")
plt.tight_layout()
plt.savefig(FIG / "11_algorithm_agreement.png", dpi=160)
plt.close()

# real silhouette vs shuffled data
null = pd.read_csv(OUT / "null_model_silhouette.csv")
plt.figure(figsize=(6.5, 4))
plt.plot(null["K"], null["real_silhouette"], "o-", label="Real data")
plt.plot(null["K"], null["null_mean"], "s--", label="Shuffled data (mean)")
plt.fill_between(null["K"], null["null_mean"] - null["null_sd"],
                 null["null_mean"] + null["null_sd"], alpha=0.2)
plt.xlabel("K")
plt.ylabel("Silhouette")
plt.title("Real vs shuffled silhouette")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "12_real_vs_shuffled.png", dpi=160)
plt.close()

# PCA plot
pca = PCA(n_components=2, random_state=42)
xy = pca.fit_transform(X)
plt.figure(figsize=(6.5, 5))
for c in (0, 1):
    m = lab == c
    plt.scatter(xy[m, 0], xy[m, 1], s=22, alpha=0.7, label=f"Group {c} (n={m.sum()})")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
plt.title("K-means groups (K=2) on the first two PCs")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "13_pca_k2.png", dpi=160)
plt.close()

print("Saved figures 09-13")
