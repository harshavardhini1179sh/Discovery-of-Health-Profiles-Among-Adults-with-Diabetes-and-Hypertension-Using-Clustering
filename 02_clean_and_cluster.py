# Harsha Vardhini Periyasswami | 002904647
# Clean data, pick K, run K-means, compare with hierarchical clustering.

from __future__ import annotations
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
)
from sklearn.decomposition import PCA
from scipy.stats import kruskal, chi2_contingency

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CLUSTER_FEATS = ["HbA1c", "SBP", "DBP", "BMI", "Waist", "TotalChol", "HDL"]
EXTERNAL_NUM = ["Age", "SleepHours", "IncomeRatio", "SedentaryMin", "WeeklyVigorousRecMin"]
EXTERNAL_CAT = ["Sex", "OnRxMeds", "SMQ020", "AnyVigorousRec"]


def iqr_flag(s, k=3.0):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)


cohort = pd.read_csv(OUT / "cohort_diabetes_htn.csv")
print("Cohort size:", len(cohort))

df = cohort.dropna(subset=CLUSTER_FEATS).copy()
print("Complete cases:", len(df))

# flagged with 3*IQR but kept, high values are possible in diabetes
print("\nOutliers (3*IQR):")
outlier_counts = {}
for c in CLUSTER_FEATS:
    n = int(iqr_flag(df[c]).sum())
    outlier_counts[c] = n
    print(f"  {c}: {n}")
pd.Series(outlier_counts, name="n_iqr3_outliers").to_csv(OUT / "outlier_iqr_counts.csv")

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
axes = axes.ravel()
for i, c in enumerate(CLUSTER_FEATS):
    sns.boxplot(y=df[c], ax=axes[i], color="lightblue")
    axes[i].set_title(c)
axes[-1].axis("off")
plt.suptitle("Boxplots of the clustering features")
plt.tight_layout()
plt.savefig(FIG / "00_outlier_boxplots.png", dpi=150)
plt.close()

scaler = StandardScaler()
X = scaler.fit_transform(df[CLUSTER_FEATS])

print("\nChoosing K")
rows = []
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = km.fit_predict(X)
    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)
    rows.append({"K": k, "inertia": km.inertia_, "silhouette": sil, "davies_bouldin": db})
    print(f"K={k}: silhouette={sil:.3f}  DB={db:.3f}  inertia={km.inertia_:.1f}")

metrics = pd.DataFrame(rows)
metrics.to_csv(OUT / "k_selection_metrics.csv", index=False)

best = metrics.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).iloc[0]
BEST_K = int(best["K"])
print(f"Best K = {BEST_K} (silhouette {best['silhouette']:.3f})")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
axes[0].plot(metrics["K"], metrics["inertia"], marker="o")
axes[0].set_title("Elbow (inertia)")
axes[0].set_xlabel("K")
axes[1].plot(metrics["K"], metrics["silhouette"], marker="o", color="green")
axes[1].set_title("Silhouette (higher better)")
axes[1].set_xlabel("K")
axes[1].axvline(BEST_K, color="red", ls="--", alpha=0.6)
axes[2].plot(metrics["K"], metrics["davies_bouldin"], marker="o", color="orange")
axes[2].set_title("Davies-Bouldin (lower better)")
axes[2].set_xlabel("K")
axes[2].axvline(BEST_K, color="red", ls="--", alpha=0.6)
plt.tight_layout()
plt.savefig(FIG / "01_k_selection.png", dpi=150)
plt.close()

# final K-means, then check other random seeds give the same groups
km_final = KMeans(n_clusters=BEST_K, n_init=20, random_state=42)
df["cluster"] = km_final.fit_predict(X)

seed_profiles = []
seed_aris = []
base_lab = df["cluster"].values
for seed in [0, 1, 7, 42, 99]:
    lab = KMeans(n_clusters=BEST_K, n_init=20, random_state=seed).fit_predict(X)
    seed_aris.append(adjusted_rand_score(base_lab, lab))
    tmp = df.copy()
    tmp["c"] = lab
    prof = tmp.groupby("c")[CLUSTER_FEATS].mean().sort_values("BMI").reset_index(drop=True)
    seed_profiles.append(prof.values.flatten())

corrs = []
for i in range(len(seed_profiles)):
    for j in range(i + 1, len(seed_profiles)):
        corrs.append(np.corrcoef(seed_profiles[i], seed_profiles[j])[0, 1])
print(f"\nOther seeds: profile correlation {np.mean(corrs):.3f}, ARI {np.mean(seed_aris):.3f}")
pd.DataFrame({
    "seed": [0, 1, 7, 42, 99],
    "ARI_vs_seed42": seed_aris,
}).to_csv(OUT / "seed_stability_ari.csv", index=False)

hier = AgglomerativeClustering(n_clusters=BEST_K, linkage="ward")
df["cluster_hier"] = hier.fit_predict(X)
ari_hier = adjusted_rand_score(df["cluster"], df["cluster_hier"])
print(f"K-means vs hierarchical ARI = {ari_hier:.3f}")
ct = pd.crosstab(df["cluster"], df["cluster_hier"])
print(ct.to_string())
ct.to_csv(OUT / "kmeans_vs_hier_crosstab.csv")

print("\nDifferences between the groups")
stat_rows = []
for c in CLUSTER_FEATS + EXTERNAL_NUM:
    if c not in df.columns:
        continue
    groups = [g[c].dropna().values for _, g in df.groupby("cluster")]
    if min(len(g) for g in groups) < 3:
        continue
    try:
        stat, p = kruskal(*groups)
        role = "clustering_feature" if c in CLUSTER_FEATS else "external"
        stat_rows.append({"variable": c, "test": "Kruskal-Wallis", "stat": stat, "p": p, "role": role})
        print(f"  {c:22s}  H={stat:8.2f}  p={p:.4g}  [{role}]")
    except Exception as e:
        print("  skip", c, e)

for c in EXTERNAL_CAT:
    if c not in df.columns:
        continue
    ct_c = pd.crosstab(df["cluster"], df[c])
    if min(ct_c.shape) < 2:
        continue
    chi2, p_c, _, _ = chi2_contingency(ct_c)
    stat_rows.append({"variable": c, "test": "chi-square", "stat": chi2, "p": p_c, "role": "external"})
    print(f"  {c:22s}  chi2={chi2:6.2f}  p={p_c:.4g}  [external]")

pd.DataFrame(stat_rows).to_csv(OUT / "cluster_stat_tests.csv", index=False)

print("\nGroup means")
means = df.groupby("cluster")[CLUSTER_FEATS + ["Age"]].mean().round(2)
counts = df["cluster"].value_counts().sort_index()
means["n"] = counts
print(means.to_string())
means.to_csv(OUT / "cluster_means.csv")

life_cols = [c for c in EXTERNAL_NUM if c in df.columns]
if life_cols:
    life_means = df.groupby("cluster")[life_cols].mean().round(2)
    life_means["n"] = counts
    life_means.to_csv(OUT / "cluster_lifestyle_means.csv")

pca = PCA(n_components=2, random_state=42)
xy = pca.fit_transform(X)
df["PC1"] = xy[:, 0]
df["PC2"] = xy[:, 1]
plt.figure(figsize=(7, 5))
sns.scatterplot(data=df, x="PC1", y="PC2", hue="cluster", palette="tab10", s=35, alpha=0.8)
plt.title(f"PCA of clustering features (K={BEST_K}); explained var="
          f"{pca.explained_variance_ratio_.sum():.2f}")
plt.tight_layout()
plt.savefig(FIG / "02_pca_clusters.png", dpi=150)
plt.close()

std_means = df.groupby("cluster")[CLUSTER_FEATS].mean()
std_means = (std_means - df[CLUSTER_FEATS].mean()) / df[CLUSTER_FEATS].std()
plt.figure(figsize=(8, 3.5))
sns.heatmap(std_means, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Cluster means (z-score vs overall cohort)")
plt.tight_layout()
plt.savefig(FIG / "03_cluster_heatmap.png", dpi=150)
plt.close()

df.to_csv(OUT / "cohort_with_clusters.csv", index=False)
print("\nSaved cohort_with_clusters.csv")
