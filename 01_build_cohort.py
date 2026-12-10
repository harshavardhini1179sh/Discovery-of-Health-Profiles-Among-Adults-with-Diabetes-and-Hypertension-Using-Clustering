# Harsha Vardhini Periyasswami | 002904647
# Merge NHANES files and keep adults with both diabetes and hypertension.

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)


def read_xpt(name):
    return pd.read_sas(DATA / name, format="xport")


def clean_refuse(s, hard_missing=7777):
    # 7777 and above are refuse / don't know codes
    s = pd.to_numeric(s, errors="coerce")
    return s.where(s < hard_missing)


print("Loading NHANES files")
demo = read_xpt("DEMO_L.xpt")
diq = read_xpt("DIQ_L.xpt")
bpq = read_xpt("BPQ_L.xpt")
bpx = read_xpt("BPXO_L.xpt")
bmx = read_xpt("BMX_L.xpt")
ghb = read_xpt("GHB_L.xpt")
tchol = read_xpt("TCHOL_L.xpt")
hdl = read_xpt("HDL_L.xpt")
paq = read_xpt("PAQ_L.xpt")
smq = read_xpt("SMQ_L.xpt")
slq = read_xpt("SLQ_L.xpt")
inq = read_xpt("INQ_L.xpt")
rxq = read_xpt("RXQ_RX_L.xpt")

print("DEMO rows:", len(demo))
# RXQ_RX_L only has yes/no medicine questions, no drug count, so RXQ033 is used
print("RXQ columns:", list(rxq.columns))

demo_c = demo[[
    "SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH3", "INDFMPIR", "DMDEDUC2",
    "WTMEC2YR", "WTINT2YR", "SDMVSTRA", "SDMVPSU",
]].copy()
diq_c = diq[["SEQN", "DIQ010"]].copy()
bpq_c = bpq[["SEQN", "BPQ020", "BPQ080"]].copy()
bpx_c = bpx[["SEQN", "BPXOSY1", "BPXODI1", "BPXOSY2", "BPXODI2", "BPXOSY3", "BPXODI3"]].copy()
bmx_c = bmx[["SEQN", "BMXBMI", "BMXWAIST"]].copy()
ghb_c = ghb[["SEQN", "LBXGH"]].copy()
tchol_c = tchol[["SEQN", "LBXTC"]].copy()
hdl_c = hdl[["SEQN", "LBDHDD"]].copy()
paq_c = paq[["SEQN", "PAD680", "PAD790Q", "PAD790U", "PAD800"]].copy()
smq_c = smq[["SEQN", "SMQ020", "SMQ040"]].copy()
slq_c = slq[["SEQN", "SLD012"]].copy()
inq_c = inq[["SEQN", "INDFMMPI"]].copy()
rxq_c = rxq[["SEQN", "RXQ033", "RXQ050"]].copy()

print("\nMerging on SEQN")
df = demo_c
for part in [diq_c, bpq_c, bpx_c, bmx_c, ghb_c, tchol_c, hdl_c, paq_c, smq_c, slq_c, inq_c, rxq_c]:
    df = df.merge(part, on="SEQN", how="left")
print("Merged shape:", df.shape)
assert df["SEQN"].is_unique, "Duplicate SEQN after merge"

sys_cols = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
dia_cols = ["BPXODI1", "BPXODI2", "BPXODI3"]
df["SBP"] = df[sys_cols].mean(axis=1, skipna=True)
df["DBP"] = df[dia_cols].mean(axis=1, skipna=True)

df = df.rename(columns={
    "LBXGH": "HbA1c",
    "BMXBMI": "BMI",
    "BMXWAIST": "Waist",
    "LBXTC": "TotalChol",
    "LBDHDD": "HDL",
    "RIDAGEYR": "Age",
    "RIAGENDR": "Sex",
    "SLD012": "SleepHours",
    "INDFMMPI": "IncomeRatio",
    "PAD680": "SedentaryMin",
    "RXQ033": "OnRxMeds",
})

df["SedentaryMin"] = clean_refuse(df["SedentaryMin"])
df.loc[df["SedentaryMin"] > 1440, "SedentaryMin"] = np.nan  # more than 24 hours a day

pad790q = clean_refuse(df["PAD790Q"])
pad800 = clean_refuse(df["PAD800"])
unit = df["PAD790U"].astype(str).str.replace("b'", "", regex=False).str.replace("'", "", regex=False)
vig_days_week = pad790q.where(unit.str.upper().str.startswith("W") & (pad790q <= 7))
df["VigorousRecDaysPerWeek"] = vig_days_week
df["VigorousRecMinPerDay"] = pad800.where(pad800 <= 600)
df["WeeklyVigorousRecMin"] = df["VigorousRecDaysPerWeek"] * df["VigorousRecMinPerDay"]
df["AnyVigorousRec"] = (df["WeeklyVigorousRecMin"].fillna(0) > 0).astype(float)
df.loc[df["WeeklyVigorousRecMin"].isna() & df["VigorousRecDaysPerWeek"].isna(), "AnyVigorousRec"] = np.nan

# diabetes: doctor said yes, or HbA1c >= 6.5
# hypertension: doctor said yes, or average BP >= 140/90
df["diabetes_dx"] = (df["DIQ010"] == 1)
df["htn_dx"] = (df["BPQ020"] == 1)
df["diabetes_lab"] = df["HbA1c"] >= 6.5
df["htn_measured"] = (df["SBP"] >= 140) | (df["DBP"] >= 90)
df["has_diabetes"] = df["diabetes_dx"] | df["diabetes_lab"].fillna(False)
df["has_htn"] = df["htn_dx"] | df["htn_measured"].fillna(False)

adults = df[df["Age"] >= 18].copy()
print("\nAdults (Age >= 18):", len(adults))
print("  diabetes (dx or HbA1c>=6.5):", int(adults["has_diabetes"].sum()))
print("  hypertension (dx or measured):", int(adults["has_htn"].sum()))

cohort = adults[adults["has_diabetes"] & adults["has_htn"]].copy()
print("\nAdults with both diabetes and hypertension:", len(cohort))
assert cohort["SEQN"].is_unique

print("\nHow diabetes was defined:")
print("  doctor dx only:", int((cohort["diabetes_dx"] & ~cohort["diabetes_lab"].fillna(False)).sum()))
print("  lab only (no dx):", int((~cohort["diabetes_dx"] & cohort["diabetes_lab"].fillna(False)).sum()))
print("  both dx + lab:", int((cohort["diabetes_dx"] & cohort["diabetes_lab"].fillna(False)).sum()))
print("How hypertension was defined:")
print("  doctor dx only:", int((cohort["htn_dx"] & ~cohort["htn_measured"].fillna(False)).sum()))
print("  measured only:", int((~cohort["htn_dx"] & cohort["htn_measured"].fillna(False)).sum()))
print("  both dx + measured:", int((cohort["htn_dx"] & cohort["htn_measured"].fillna(False)).sum()))

cluster_feats = ["HbA1c", "SBP", "DBP", "BMI", "Waist", "TotalChol", "HDL"]
print("\nMissing values in the clustering features:")
print(cohort[cluster_feats].isna().sum().to_string())
print("Rows with all 7 features:", int(cohort[cluster_feats].notna().all(axis=1).sum()))

print("\nSummary of the cohort:")
print(cohort[["Age", "Sex"] + cluster_feats].describe().round(2).to_string())

adults.to_csv(OUT / "adults_merged.csv", index=False)
cohort.to_csv(OUT / "cohort_diabetes_htn.csv", index=False)
print("\nSaved adults_merged.csv and cohort_diabetes_htn.csv")
