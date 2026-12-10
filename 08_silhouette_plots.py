# Harsha Vardhini Periyasswami | 002904647
# Silhouette for each person, K = 2 to 5.

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples, adjusted_rand_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CLUSTER_FEATS = ["HbA1c", "SBP", "DBP", "BMI", "Waist", "TotalChol", "HDL"]
K_LIST = [2, 3, 4, 5]
SEED = 42


def main():
    df = pd.read_csv(OUT / "kmeans_labels.csv")
    X = StandardScaler().fit_transform(df[CLUSTER_FEATS].values)

    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, k in zip(axes.ravel(), K_LIST):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        labels = km.fit_predict(X)
        s_all = silhouette_samples(X, labels)
        mean_s = silhouette_score(X, labels)
        y_lower = 10
        for c in range(k):
            s_c = np.sort(s_all[labels == c])
            size = len(s_c)
            ax.fill_betweenx(np.arange(y_lower, y_lower + size), 0, s_c, alpha=0.7)
            ax.text(-0.08, y_lower + 0.5 * size, f"C{c} (n={size})", fontsize=9)
            y_lower += size + 10
            rows.append({
                "K": k,
                "cluster": c,
                "n": size,
                "mean_silhouette_cluster": round(float(s_c.mean()), 4),
                "n_negative": int((s_c < 0).sum()),
                "frac_negative": round(float((s_c < 0).mean()), 4),
                "overall_mean_silhouette_K": round(float(mean_s), 4),
            })
        ax.axvline(mean_s, color="red", linestyle="--", label=f"mean = {mean_s:.3f}")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"K = {k}")
        ax.set_xlabel("Silhouette value (per person)")
        ax.set_yticks([])
        ax.set_xlim(-0.3, 0.7)
        ax.legend(loc="lower right", fontsize=8)
        print(f"K={k}: mean silhouette={mean_s:.4f}")

    fig.suptitle("Silhouette value of each person by group (K-means)")
    fig.tight_layout()
    fig.savefig(FIG / "17_silhouette_plots_K2to5.png", dpi=200)
    plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "silhouette_per_sample_summary.csv", index=False)

    # K=2 here should give the same groups as script 05
    km2 = KMeans(n_clusters=2, n_init=20, random_state=SEED).fit(X)
    ari = adjusted_rand_score(df["cluster_baseline"].values, km2.labels_)
    print(f"ARI with the saved K=2 labels = {ari:.4f}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
