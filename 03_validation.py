# Harsha Vardhini Periyasswami | 002904647
# Check if the K-means groups hold up: bootstrap, shuffle test, other algorithms.

from __future__ import annotations
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from scipy.stats import kruskal, chi2_contingency, mannwhitneyu

warnings.filterwarnings("ignore")
np.random.seed(42)

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

CLUSTER_FEATS = ["HbA1c", "SBP", "DBP", "BMI", "Waist", "TotalChol", "HDL"]
# not used to build the clusters
EXTERNAL_NUM = ["Age", "SleepHours", "IncomeRatio", "SedentaryMin", "WeeklyVigorousRecMin"]
EXTERNAL_CAT = ["Sex", "OnRxMeds", "SMQ020", "AnyVigorousRec"]
N_BOOT = 100
N_NULL = 200
K_RANGE = range(2, 7)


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


def iqr_mask(frame, cols, k=3.0):
    bad = pd.Series(False, index=frame.index)
    for c in cols:
        q1, q3 = frame[c].quantile(0.25), frame[c].quantile(0.75)
        iqr = q3 - q1
        bad |= (frame[c] < q1 - k * iqr) | (frame[c] > q3 + k * iqr)
    return bad


def fit_labels(method, X, k, random_state=42):
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=20, random_state=random_state).fit_predict(X)
    if method == "hier":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    if method == "gmm":
        return GaussianMixture(n_components=k, random_state=random_state, n_init=5).fit(X).predict(X)
    raise ValueError(method)


def internal_scores(X, labels):
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def bootstrap_ari_fixed_scale(X, k, n_boot=N_BOOT, method="kmeans"):
    n = X.shape[0]
    base = fit_labels(method, X, k, 42)
    aris = []
    for b in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        uniq, first = np.unique(idx, return_index=True)
        lab_full = fit_labels(method, X[idx], k, 1000 + b)
        aris.append(adjusted_rand_score(base[uniq], lab_full[first]))
    return np.asarray(aris, dtype=float)


def bootstrap_ari_refit_scaler(raw, k, n_boot=N_BOOT):
    # same thing, but standardize again inside each resample
    n = len(raw)
    base_X = StandardScaler().fit_transform(raw)
    base = fit_labels("kmeans", base_X, k, 42)
    aris = []
    for b in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        uniq, first = np.unique(idx, return_index=True)
        Xb = StandardScaler().fit_transform(raw[idx])
        lab_full = fit_labels("kmeans", Xb, k, 2000 + b)
        aris.append(adjusted_rand_score(base[uniq], lab_full[first]))
    return np.asarray(aris, dtype=float)


def null_model_silhouette(X, k, n_perm=N_NULL):
    # shuffle each column so real relationships are gone
    real = float(silhouette_score(X, fit_labels("kmeans", X, k, 42)))
    rng = np.random.default_rng(0)
    nulls = []
    for i in range(n_perm):
        Xn = X.copy()
        for j in range(Xn.shape[1]):
            rng.shuffle(Xn[:, j])
        nulls.append(float(silhouette_score(Xn, fit_labels("kmeans", Xn, k, 42 + i))))
    nulls = np.asarray(nulls)
    p_mc = (1 + np.sum(nulls >= real)) / (1 + n_perm)
    return real, nulls, float(p_mc)


cohort = pd.read_csv(OUT / "cohort_diabetes_htn.csv")
log(f"Cohort n={len(cohort)}")

# are the dropped rows different from the kept rows?
miss = cohort[CLUSTER_FEATS].isna()
cohort["complete7"] = (~miss.any(axis=1)).astype(int)
log(f"Complete cases={int(cohort['complete7'].sum())}  dropped={int((cohort['complete7']==0).sum())}")

bias_rows = []
for c in ["Age", "Sex", "HbA1c", "SBP", "DBP", "BMI", "Waist", "TotalChol", "HDL",
          "SleepHours", "IncomeRatio", "SedentaryMin"]:
    a = cohort.loc[cohort["complete7"] == 1, c].dropna()
    b = cohort.loc[cohort["complete7"] == 0, c].dropna()
    if len(a) < 10 or len(b) < 10:
        continue
    if c == "Sex":
        ct = pd.crosstab(cohort["complete7"], cohort["Sex"])
        chi2, p, _, _ = chi2_contingency(ct)
        bias_rows.append({"variable": c, "included_n": len(a), "excluded_n": len(b),
                          "included_mean": a.mean(), "excluded_mean": b.mean(),
                          "test": "chi2", "p": p, "effect_cliffs_delta": np.nan})
    else:
        _, p = mannwhitneyu(a, b, alternative="two-sided")
        bias_rows.append({"variable": c, "included_n": len(a), "excluded_n": len(b),
                          "included_mean": a.mean(), "excluded_mean": b.mean(),
                          "test": "MannWhitney", "p": p,
                          "effect_cliffs_delta": cliffs_delta(a.values, b.values)})
bias = pd.DataFrame(bias_rows)
bias["p_bh"] = bh_adjust(bias["p"].values)
bias.to_csv(OUT / "missingness_selection_bias.csv", index=False)

cc7 = cohort.dropna(subset=CLUSTER_FEATS).copy()
raw = cc7[CLUSTER_FEATS].to_numpy(dtype=float)
scaler = StandardScaler()
X = scaler.fit_transform(raw)
log(f"BMI-Waist correlation = {cc7['BMI'].corr(cc7['Waist']):.3f}")

log("\nInternal scores for K = 2 to 6")
internal_rows = []
for k in K_RANGE:
    lab = fit_labels("kmeans", X, k, 42)
    sc = internal_scores(X, lab)
    sizes = tuple(int(x) for x in np.bincount(lab))
    internal_rows.append({"K": k, **sc, "sizes": str(sizes), "min_size": min(sizes)})
    log(f"K={k}: sil={sc['silhouette']:.3f} DB={sc['davies_bouldin']:.3f} "
        f"CH={sc['calinski_harabasz']:.1f} sizes={sizes}")
internal = pd.DataFrame(internal_rows)
internal.to_csv(OUT / "internal_validity_by_k.csv", index=False)
BEST_K = int(internal.sort_values("silhouette", ascending=False).iloc[0]["K"])
log(f"Best K by silhouette = {BEST_K}")

log(f"\nBootstrap ARI ({N_BOOT} resamples)")
boot_rows = []
boot_dist_frames = []
for k in K_RANGE:
    aris = bootstrap_ari_fixed_scale(X, k, N_BOOT)
    boot_rows.append({
        "K": k, "n_boot": N_BOOT,
        "bootstrap_ARI_mean": float(aris.mean()),
        "bootstrap_ARI_sd": float(aris.std()),
        "bootstrap_ARI_q05": float(np.quantile(aris, 0.05)),
        "bootstrap_ARI_q50": float(np.quantile(aris, 0.50)),
        "bootstrap_ARI_q95": float(np.quantile(aris, 0.95)),
    })
    boot_dist_frames.append(pd.DataFrame({"K": k, "ARI": aris, "pipeline": "fixed_scale"}))
    log(f"K={k}: mean={aris.mean():.3f}  "
        f"5th-95th percentile [{np.quantile(aris,0.05):.3f}, {np.quantile(aris,0.95):.3f}]")
pd.DataFrame(boot_rows).to_csv(OUT / "bootstrap_ari_stability.csv", index=False)

log(f"\nBootstrap ARI, scaler refit in each resample (K={BEST_K})")
aris_refit = bootstrap_ari_refit_scaler(raw, BEST_K, N_BOOT)
boot_dist_frames.append(pd.DataFrame({"K": BEST_K, "ARI": aris_refit, "pipeline": "refit_scaler"}))
refit_summary = {
    "K": BEST_K, "n_boot": N_BOOT,
    "bootstrap_ARI_mean": float(aris_refit.mean()),
    "bootstrap_ARI_sd": float(aris_refit.std()),
    "bootstrap_ARI_q05": float(np.quantile(aris_refit, 0.05)),
    "bootstrap_ARI_q95": float(np.quantile(aris_refit, 0.95)),
}
pd.DataFrame([refit_summary]).to_csv(OUT / "bootstrap_ari_refit_scaler.csv", index=False)
pd.concat(boot_dist_frames).to_csv(OUT / "bootstrap_ari_distributions.csv", index=False)
log(f"mean ARI={aris_refit.mean():.3f}  "
    f"5th-95th percentile [{np.quantile(aris_refit,0.05):.3f}, {np.quantile(aris_refit,0.95):.3f}]")

log(f"\nShuffle test ({N_NULL} shuffles)")
null_rows = []
null_dists = []
for k in K_RANGE:
    real, nulls, p_mc = null_model_silhouette(X, k, N_NULL)
    null_rows.append({
        "K": k, "n_perm": N_NULL,
        "real_silhouette": real,
        "null_mean": float(nulls.mean()),
        "null_sd": float(nulls.std()),
        "null_q05": float(np.quantile(nulls, 0.05)),
        "null_q50": float(np.quantile(nulls, 0.50)),
        "null_q95": float(np.quantile(nulls, 0.95)),
        "real_minus_null_mean": real - float(nulls.mean()),
        "monte_carlo_p_ge_real": p_mc,
    })
    null_dists.append(pd.DataFrame({"K": k, "null_silhouette": nulls}))
    log(f"K={k}: real={real:.3f} null_mean={nulls.mean():.3f} "
        f"gap={real-nulls.mean():.3f} p={p_mc:.4f}")
pd.DataFrame(null_rows).to_csv(OUT / "null_model_silhouette.csv", index=False)
pd.concat(null_dists).to_csv(OUT / "null_model_distributions.csv", index=False)

log("\nK-means vs hierarchical vs GMM")
agree_rows = []
for k in K_RANGE:
    km = fit_labels("kmeans", X, k, 42)
    hi = fit_labels("hier", X, k, 42)
    gm = fit_labels("gmm", X, k, 42)
    agree_rows.append({
        "K": k,
        "ARI_km_hier": adjusted_rand_score(km, hi),
        "NMI_km_hier": normalized_mutual_info_score(km, hi),
        "ARI_km_gmm": adjusted_rand_score(km, gm),
        "NMI_km_gmm": normalized_mutual_info_score(km, gm),
        "ARI_hier_gmm": adjusted_rand_score(hi, gm),
    })
    log(f"K={k}: ARI(km,hier)={agree_rows[-1]['ARI_km_hier']:.3f} "
        f"ARI(km,gmm)={agree_rows[-1]['ARI_km_gmm']:.3f}")
pd.DataFrame(agree_rows).to_csv(OUT / "algorithm_agreement_ari.csv", index=False)

cc7 = cc7.copy()
cc7["cluster"] = fit_labels("kmeans", X, BEST_K, 42)

# median imputation, dropping waist, dropping outliers
log("\nSensitivity checks")
imp = SimpleImputer(strategy="median")
X_imp = StandardScaler().fit_transform(imp.fit_transform(cohort[CLUSTER_FEATS]))
lab_imp = fit_labels("kmeans", X_imp, BEST_K, 42)
cohort_imp = cohort.copy()
cohort_imp["cluster_imp"] = lab_imp
merged = cc7[["SEQN", "cluster"]].merge(cohort_imp[["SEQN", "cluster_imp"]], on="SEQN")
ari_imp = adjusted_rand_score(merged["cluster"], merged["cluster_imp"])

feats_nw = [f for f in CLUSTER_FEATS if f != "Waist"]
X_nw = StandardScaler().fit_transform(cc7[feats_nw])
ari_nw = adjusted_rand_score(cc7["cluster"], fit_labels("kmeans", X_nw, BEST_K, 42))

out_flag = iqr_mask(cc7, CLUSTER_FEATS, 3.0)
cc_out = cc7.loc[~out_flag].copy()
X_out = StandardScaler().fit_transform(cc_out[CLUSTER_FEATS])
lab_out = fit_labels("kmeans", X_out, BEST_K, 42)
cc_out["cluster_out"] = lab_out
ov = cc7.loc[~out_flag, ["SEQN", "cluster"]].merge(cc_out[["SEQN", "cluster_out"]], on="SEQN")
ari_out = adjusted_rand_score(ov["cluster"], ov["cluster_out"])
pd.DataFrame([
    {"comparison": "complete_case_vs_median_imputed", "ARI": ari_imp},
    {"comparison": "with_waist_vs_without_waist", "ARI": ari_nw},
    {"comparison": "vs_outlier_removed", "ARI": ari_out},
]).to_csv(OUT / "sensitivity_ari.csv", index=False)
log(f"ARI imputed={ari_imp:.3f}  no waist={ari_nw:.3f}  outliers removed={ari_out:.3f}")

log("\nVariables not used in clustering (Benjamini-Hochberg adjusted)")
ext_rows = []
for c in EXTERNAL_NUM:
    groups = [g[c].dropna().values for _, g in cc7.groupby("cluster")]
    ns = [len(g) for g in groups]
    if min(ns) < 5:
        continue
    h, p = kruskal(*groups)
    keys = sorted(cc7["cluster"].unique())
    deltas = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a = cc7.loc[cc7["cluster"] == keys[i], c].dropna().values
            b = cc7.loc[cc7["cluster"] == keys[j], c].dropna().values
            if len(a) and len(b):
                deltas.append(abs(cliffs_delta(a, b)))
    ext_rows.append({
        "variable": c, "test": "Kruskal", "stat": h, "p": p,
        "group_ns": str(ns),
        "max_abs_cliffs_delta": max(deltas) if deltas else np.nan,
        "role": "external",
    })
for c in EXTERNAL_CAT:
    if c not in cc7.columns:
        continue
    ct = pd.crosstab(cc7["cluster"], cc7[c])
    if min(ct.shape) < 2:
        continue
    chi2, p, _, _ = chi2_contingency(ct)
    ext_rows.append({
        "variable": c, "test": "chi2", "stat": chi2, "p": p,
        "group_ns": str(ct.sum(axis=1).tolist()),
        "max_abs_cliffs_delta": np.nan, "role": "external",
    })
ext = pd.DataFrame(ext_rows)
ext["p_bh"] = bh_adjust(ext["p"].values)
ext.to_csv(OUT / "external_variable_tests.csv", index=False)
log(ext[["variable", "p", "p_bh", "max_abs_cliffs_delta", "group_ns"]].round(4).to_string(index=False))

cc7.to_csv(OUT / "cohort_with_clusters.csv", index=False)

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(internal["K"], internal["silhouette"], "o-")
axes[0, 0].set_title("Silhouette by K")
axes[0, 1].plot(internal["K"], internal["calinski_harabasz"], "o-", color="purple")
axes[0, 1].set_title("Calinski-Harabasz by K")
boot = pd.read_csv(OUT / "bootstrap_ari_stability.csv")
axes[1, 0].errorbar(boot["K"], boot["bootstrap_ARI_mean"],
                    yerr=[boot["bootstrap_ARI_mean"] - boot["bootstrap_ARI_q05"],
                          boot["bootstrap_ARI_q95"] - boot["bootstrap_ARI_mean"]],
                    fmt="o-", color="green")
axes[1, 0].set_title(f"Bootstrap ARI (n={N_BOOT}) with 5-95% quantiles")
axes[1, 0].set_ylim(0, 1.05)
null = pd.read_csv(OUT / "null_model_silhouette.csv")
axes[1, 1].plot(null["K"], null["real_silhouette"], "o-", label="real")
axes[1, 1].plot(null["K"], null["null_mean"], "s--", label="null mean")
axes[1, 1].plot(null["K"], null["null_q95"], ":", label="null 95% quantile")
axes[1, 1].set_title(f"Real vs null silhouette (n_perm={N_NULL})")
axes[1, 1].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "05_validation.png", dpi=150)
plt.close()

agree = pd.DataFrame(agree_rows)
plt.figure(figsize=(6, 4))
plt.plot(agree["K"], agree["ARI_km_hier"], "o-", label="KMeans vs Hier ARI")
plt.plot(agree["K"], agree["ARI_km_gmm"], "s-", label="KMeans vs GMM ARI")
plt.ylim(0, 1.05)
plt.xlabel("K")
plt.ylabel("ARI")
plt.title("Agreement between algorithms")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "06_algorithm_ari.png", dpi=150)
plt.close()
log("\nDone")
