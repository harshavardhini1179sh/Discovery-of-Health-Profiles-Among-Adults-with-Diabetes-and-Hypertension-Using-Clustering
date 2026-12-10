# Harsha Vardhini Periyasswami | 002904647
# DBSCAN on the same 7 features, to compare with K-means.

from __future__ import annotations
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, adjusted_rand_score

warnings.filterwarnings("ignore")
np.random.seed(42)

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ALL7 = ["HbA1c", "SBP", "DBP", "BMI", "Waist", "TotalChol", "HDL"]


def log(m):
    print(m, flush=True)


def scale(df, cols):
    return StandardScaler().fit_transform(df[cols].values)


cohort = pd.read_csv(OUT / "cohort_diabetes_htn.csv")
cc = cohort.dropna(subset=ALL7).copy()
X = scale(cc, ALL7)
log(f"Complete cases={len(cc)}")

km = KMeans(n_clusters=2, n_init=20, random_state=42).fit_predict(X)
cc["cluster_baseline"] = km

# eps values taken from the k-distance curve for each min_samples
db_rows = []
for min_samples in [5, 10, 15, 20]:
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    dists, _ = nn.kneighbors(X)
    kth = np.sort(dists[:, -1])
    eps_grid = np.unique(np.round(np.quantile(kth, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]), 3))
    log(f"min_samples={min_samples} eps candidates={eps_grid.tolist()}")
    for eps in eps_grid:
        lab = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(X)
        n_clust = len(set(lab) - {-1})
        n_noise = int((lab == -1).sum())
        n_non_noise = int(len(lab) - n_noise)
        row = {
            "eps": float(eps), "min_samples": min_samples,
            "n_clusters": n_clust, "n_noise": n_noise,
            "noise_frac": n_noise / len(lab),
            "n_non_noise": n_non_noise,
            "non_noise_frac": n_non_noise / len(lab),
            "silhouette_non_noise": np.nan,
            "ARI_vs_kmeans_non_noise": np.nan,
        }
        # silhouette and ARI only on the non-noise points
        if n_clust >= 2 and n_non_noise >= 50:
            mask = lab != -1
            try:
                row["silhouette_non_noise"] = float(silhouette_score(X[mask], lab[mask]))
                row["ARI_vs_kmeans_non_noise"] = float(adjusted_rand_score(km[mask], lab[mask]))
            except Exception:
                pass
        db_rows.append(row)
        log(f"  eps={eps:.3f} ms={min_samples}: clusters={n_clust} "
            f"noise={n_noise} ({100*n_noise/len(lab):.1f}%) "
            f"non-noise={n_non_noise} ({100*n_non_noise/len(lab):.1f}%)")

db = pd.DataFrame(db_rows)
db.to_csv(OUT / "dbscan_exploration.csv", index=False)

usable = db[(db["n_clusters"] >= 2) & (db["noise_frac"] < 0.5)]
log(f"Settings with 2+ clusters and under 50% noise: {len(usable)} of {len(db)}")
if len(usable):
    log(usable.to_string(index=False))

nn = NearestNeighbors(n_neighbors=10).fit(X)
kth = np.sort(nn.kneighbors(X)[0][:, -1])
plt.figure(figsize=(6, 4))
plt.plot(kth)
plt.xlabel("Points sorted by 10-NN distance")
plt.ylabel("10-NN distance")
plt.title("k-distance plot for DBSCAN (min_samples=10)")
plt.tight_layout()
plt.savefig(FIG / "08_dbscan_kdistance.png", dpi=150)
plt.close()

# K-means labels used by scripts 07 and 08
keep_cols = ["SEQN", "cluster_baseline"] + ALL7 + [
    "Age", "Sex", "SleepHours", "SedentaryMin", "IncomeRatio", "OnRxMeds", "SMQ020",
    "WeeklyVigorousRecMin", "AnyVigorousRec"]
for c in ["WTMEC2YR", "SDMVSTRA", "SDMVPSU"]:
    if c in cc.columns:
        keep_cols.append(c)
keep_cols = [c for c in keep_cols if c in cc.columns]
cc[keep_cols].to_csv(OUT / "kmeans_labels.csv", index=False)
log("Saved kmeans_labels.csv")
