# Harsha Vardhini Periyasswami | 002904647
# Drop features and recluster to see what the groups depend on.

from __future__ import annotations
import warnings
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from scipy.stats import kruskal, chi2_contingency, mannwhitneyu, pointbiserialr

warnings.filterwarnings("ignore")
np.random.seed(42)

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

ALL7 = ["HbA1c", "SBP", "DBP", "BMI", "Waist", "TotalChol", "HDL"]
EXTERNAL_NUM = ["Age", "SleepHours", "IncomeRatio", "SedentaryMin", "WeeklyVigorousRecMin"]
EXTERNAL_CAT = ["Sex", "OnRxMeds", "SMQ020", "AnyVigorousRec"]
N_BOOT = 100
N_NULL = 200


def log(msg):
    print(msg, flush=True)


def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    u, _ = mannwhitneyu(x, y, alternative="two-sided")
    return float((2 * u) / (len(x) * len(y)) - 1)


def bh_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, ranked[i] * n / (i + 1))
        adj[i] = prev
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out


def fit(method, X, k, rs=42):
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=20, random_state=rs).fit_predict(X)
    if method == "hier":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    if method == "gmm":
        return GaussianMixture(n_components=k, random_state=rs, n_init=5).fit(X).predict(X)
    raise ValueError(method)


def scores(X, lab):
    return dict(
        silhouette=float(silhouette_score(X, lab)),
        davies_bouldin=float(davies_bouldin_score(X, lab)),
        calinski_harabasz=float(calinski_harabasz_score(X, lab)),
        sizes=tuple(int(x) for x in np.bincount(lab) if x > 0),
    )


def bootstrap_ari(X, k, method="kmeans", n_boot=N_BOOT):
    n = len(X)
    base = fit(method, X, k, 42)
    aris = []
    for b in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        uniq, first = np.unique(idx, return_index=True)
        lab_full = fit(method, X[idx], k, 2000 + b)
        aris.append(adjusted_rand_score(base[uniq], lab_full[first]))
    return float(np.mean(aris)), float(np.std(aris))


def null_gap(X, k, method="kmeans", n_null=N_NULL):
    real = float(silhouette_score(X, fit(method, X, k, 42)))
    # same seeds as the shuffle test in 03 so the all-7 result matches
    rng = np.random.default_rng(0)
    nulls = []
    for i in range(n_null):
        Xn = X.copy()
        for j in range(Xn.shape[1]):
            rng.shuffle(Xn[:, j])
        nulls.append(float(silhouette_score(Xn, fit(method, Xn, k, 42 + i))))
    nulls = np.asarray(nulls)
    p_mc = (1 + np.sum(nulls >= real)) / (1 + n_null)
    return real, float(nulls.mean()), float(real - nulls.mean()), float(p_mc)


def scale(df, cols):
    return StandardScaler().fit_transform(df[cols].values)


cohort = pd.read_csv(OUT / "cohort_diabetes_htn.csv")
cc = cohort.dropna(subset=ALL7).copy()
log(f"Complete cases={len(cc)}")

FEATURE_SETS = {
    "all7": ALL7,
    "no_BMI": [f for f in ALL7 if f != "BMI"],
    "no_Waist": [f for f in ALL7 if f != "Waist"],
    "no_BMI_no_Waist": [f for f in ALL7 if f not in ("BMI", "Waist")],
    "body_BMI_only": ["HbA1c", "SBP", "DBP", "BMI", "TotalChol", "HDL"],
    "body_Waist_only": ["HbA1c", "SBP", "DBP", "Waist", "TotalChol", "HDL"],
    "body_only": ["BMI", "Waist"],
    "metabolic_no_body": ["HbA1c", "SBP", "DBP", "TotalChol", "HDL"],
    "glycemic_bp_only": ["HbA1c", "SBP", "DBP"],
}

X7 = scale(cc, ALL7)
pca = PCA(n_components=5, random_state=42)
Xp = pca.fit_transform(X7)
log(f"PCA var ratios={np.round(pca.explained_variance_ratio_, 3)}")

FULL_COMPARE_SETS = {"all7", "metabolic_no_body", "body_only", "glycemic_bp_only"}
records = []
ext_rows = []

for name, cols in FEATURE_SETS.items():
    X = scale(cc, cols)
    methods = ["kmeans", "hier", "gmm"] if name in FULL_COMPARE_SETS else ["kmeans", "hier"]
    for method in methods:
        for k in [2, 3]:
            lab = fit(method, X, k, 42)
            sc = scores(X, lab)
            bari, bari_sd = bootstrap_ari(X, k, method)
            real_s, null_m, gap, p_mc = null_gap(X, k, method)
            km = fit("kmeans", X, k, 42)
            ari_km = 1.0 if method == "kmeans" else adjusted_rand_score(km, lab)
            nmi_km = 1.0 if method == "kmeans" else normalized_mutual_info_score(km, lab)
            records.append({
                "feature_set": name, "n_features": len(cols), "method": method, "K": k,
                "silhouette": sc["silhouette"], "davies_bouldin": sc["davies_bouldin"],
                "calinski_harabasz": sc["calinski_harabasz"], "sizes": str(sc["sizes"]),
                "bootstrap_ARI_mean": bari, "bootstrap_ARI_sd": bari_sd,
                "null_silhouette_mean": null_m, "null_gap": gap, "null_mc_p": p_mc,
                "ARI_vs_kmeans": ari_km, "NMI_vs_kmeans": nmi_km,
            })
            log(f"{name:20s} {method:6s} K={k} sil={sc['silhouette']:.3f} "
                f"gap={gap:.3f} p={p_mc:.3f} bootARI={bari:.3f}")
            if method == "kmeans" and k == 2:
                for c in EXTERNAL_NUM:
                    groups = [g[c].dropna().values for _, g in cc.assign(_c=lab).groupby("_c")]
                    if min(map(len, groups)) < 5:
                        continue
                    h, p = kruskal(*groups)
                    deltas = []
                    keys = sorted(set(lab))
                    tmp = cc.copy(); tmp["_c"] = lab
                    for a, b in combinations(keys, 2):
                        xa = tmp.loc[tmp["_c"] == a, c].dropna().values
                        xb = tmp.loc[tmp["_c"] == b, c].dropna().values
                        if len(xa) and len(xb):
                            deltas.append(abs(cliffs_delta(xa, xb)))
                    ext_rows.append({"setting": name, "variable": c, "p": p,
                                     "max_abs_cliffs": max(deltas) if deltas else np.nan,
                                     "group_ns": str([len(g) for g in groups])})
                for c in EXTERNAL_CAT:
                    if c not in cc.columns:
                        continue
                    ct = pd.crosstab(lab, cc[c])
                    if min(ct.shape) < 2:
                        continue
                    _, p, _, _ = chi2_contingency(ct)
                    ext_rows.append({"setting": name, "variable": c, "p": p,
                                     "max_abs_cliffs": np.nan,
                                     "group_ns": str(ct.sum(axis=1).tolist())})

Xpc = Xp[:, :3]
for method in ["kmeans", "hier", "gmm"]:
    for k in [2, 3]:
        lab = fit(method, Xpc, k, 42)
        sc = scores(Xpc, lab)
        bari, bari_sd = bootstrap_ari(Xpc, k, method)
        real_s, null_m, gap, p_mc = null_gap(Xpc, k, method)
        km = fit("kmeans", Xpc, k, 42)
        ari_km = 1.0 if method == "kmeans" else adjusted_rand_score(km, lab)
        records.append({
            "feature_set": "PCA_3", "n_features": 3, "method": method, "K": k,
            "silhouette": sc["silhouette"], "davies_bouldin": sc["davies_bouldin"],
            "calinski_harabasz": sc["calinski_harabasz"], "sizes": str(sc["sizes"]),
            "bootstrap_ARI_mean": bari, "bootstrap_ARI_sd": bari_sd,
            "null_silhouette_mean": null_m, "null_gap": gap, "null_mc_p": p_mc,
            "ARI_vs_kmeans": ari_km,
            "NMI_vs_kmeans": 1.0 if method == "kmeans" else normalized_mutual_info_score(km, lab),
        })
        log(f"{'PCA_3':20s} {method:6s} K={k} sil={sc['silhouette']:.3f} gap={gap:.3f}")

res = pd.DataFrame(records)
res.to_csv(OUT / "ablation_method_comparison.csv", index=False)

ext = pd.DataFrame(ext_rows)
if len(ext):
    parts = []
    for s, g in ext.groupby("setting"):
        gg = g.copy()
        gg["p_bh"] = bh_adjust(gg["p"].values)
        parts.append(gg)
    ext = pd.concat(parts)
    ext.to_csv(OUT / "ablation_external_tests.csv", index=False)

log("\nARI of each feature set vs the 7-feature K-means groups (K=2)")
lab_all = fit("kmeans", scale(cc, ALL7), 2, 42)
cross = []
for name, cols in FEATURE_SETS.items():
    Xalt = scale(cc, cols)
    lab_alt = fit("kmeans", Xalt, 2, 42)
    sc_alt = scores(Xalt, lab_alt)
    real_s, null_m, gap, p_mc = null_gap(Xalt, 2, "kmeans")
    a = adjusted_rand_score(lab_all, lab_alt)
    cross.append({
        "vs_all7_kmeans_K2": name,
        "ARI_vs_baseline": a,
        "alt_silhouette": sc_alt["silhouette"],
        "alt_null_gap": gap,
        "alt_null_mc_p": p_mc,
        "alt_sizes": str(sc_alt["sizes"]),
    })
    log(f"  {name:20s} ARI={a:.3f}  sil={sc_alt['silhouette']:.3f} "
        f"gap={gap:.3f} p={p_mc:.3f}")
cross.append({
    "vs_all7_kmeans_K2": "PCA_3",
    "ARI_vs_baseline": adjusted_rand_score(lab_all, fit("kmeans", Xpc, 2, 42)),
    "alt_silhouette": scores(Xpc, fit("kmeans", Xpc, 2, 42))["silhouette"],
    "alt_null_gap": null_gap(Xpc, 2)[2],
    "alt_null_mc_p": null_gap(Xpc, 2)[3],
    "alt_sizes": str(scores(Xpc, fit("kmeans", Xpc, 2, 42))["sizes"]),
})
pd.DataFrame(cross).to_csv(OUT / "cross_featureset_ari.csv", index=False)

log("\nCorrelation of each feature with the K=2 group label:")
for f in ALL7:
    log(f"  {f:10s} r={pointbiserialr(lab_all, cc[f].values).correlation:.3f}")

sub = res[(res["method"] == "kmeans") & (res["K"] == 2)].copy()

fig, ax = plt.subplots(figsize=(8, 5))
for _, r in sub.iterrows():
    ax.scatter(r["null_gap"], r["bootstrap_ARI_mean"], s=80)
    ax.text(r["null_gap"] + 0.002, r["bootstrap_ARI_mean"], r["feature_set"], fontsize=8)
ax.set_xlabel("Silhouette gap over shuffled data")
ax.set_ylabel("Bootstrap ARI")
ax.set_title("Each feature set: gap vs stability (K=2)")
plt.tight_layout()
plt.savefig(FIG / "07_ablation_gap_vs_ari.png", dpi=150)
plt.close()
log("\nDone")
