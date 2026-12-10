# Discovery of Health Profiles Among Adults with Diabetes and Hypertension Using Clustering

CSC 6740 Data Mining project, Georgia State University  
Harsha Vardhini Periyasswami (Panther ID 002904647)

## About

I used clustering on NHANES August 2021 - August 2023 data to see whether adults who have both diabetes and hypertension form clear health groups. The main method is K-means. I also checked the clusters with silhouette plots, bootstrap resampling, a shuffle test, other algorithms (hierarchical, GMM, DBSCAN), and feature removal.

The full report is in `report/`.

## Data

13 NHANES files (.xpt) from the CDC website: https://wwwn.cdc.gov/nchs/nhanes/

They are in `data/`: DEMO_L, DIQ_L, BPQ_L, BPXO_L, BMX_L, GHB_L, TCHOL_L, HDL_L, PAQ_L, SMQ_L, SLQ_L, INQ_L, RXQ_RX_L.

- Adults: age 18 or older
- Diabetes: doctor told them, or HbA1c >= 6.5%
- Hypertension: doctor told them, or average BP >= 140/90
- Clustering features: HbA1c, systolic BP, diastolic BP, BMI, waist, total cholesterol, HDL

## Files

- `01_build_cohort.py` - merges the files and keeps adults with both conditions (895 people)
- `02_clean_and_cluster.py` - outliers, standardizing, choosing K, K-means and hierarchical clustering
- `03_validation.py` - bootstrap ARI, shuffle test, GMM, sensitivity checks and outside variables
- `04_feature_removal.py` - runs K-means again with some features removed
- `05_dbscan.py` - DBSCAN with 28 settings, also saves the K-means labels
- `06_figures.py` - figures used in the report and slides
- `07_decision_tree_random_forest.py` - decision tree and random forest on the K-means groups
- `08_silhouette_plots.py` - silhouette plot of each person for K = 2 to 5

Results are saved in `outputs/` and figures in `outputs/figures/`.

## How to run

```bash
pip install -r requirements.txt

python 01_build_cohort.py
python 02_clean_and_cluster.py
python 03_validation.py
python 04_feature_removal.py
python 05_dbscan.py
python 06_figures.py
python 07_decision_tree_random_forest.py
python 08_silhouette_plots.py
```

Run them in this order, because each script uses the output of the earlier ones. Scripts 03 and 04 take a few minutes.

## Main result

K = 2 was the best choice (silhouette 0.171, only 3 of 606 people with a negative silhouette). The two groups were stable (bootstrap ARI 0.76), better than shuffled data (p = 0.005), and different in age and physical activity. BMI and waist alone gave almost the same groups (ARI 0.71), so body size is what separates these patients the most.
