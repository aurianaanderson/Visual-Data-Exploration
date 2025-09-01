import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
from sklearn_extra.cluster import KMedoids
import gower



Input_file = "clustered_xyz_mobile_data.csv"
Output_file = "clustered_xyz_mobile_data.csv"

# --- loading in data ---

data = pd.read_csv(Input_file)


mc_numeric = [
    "Engagement_score"
    ,"Tech_literacy_score"
    ,"Average_monthly_data_usage"
    ,"Telecom provider tenure"
    ,"Voice_service_usage_clean"
    ,"Streaming hours"
    ,"Annual Household income"
    ,"Debt to income ratio"
]

mc_categorical = [
    "Engagement_level"
    ,"Tech_literacy_level"
    ,"Home_internet_plan_binary"
    ,"International plan"
    ,"Region_updated"
    ,"town_size_updated"
]

K_trial = range(2,15) #this will try the range 2-14

cols = mc_numeric + mc_categorical
data_mixed = data[cols].copy()

# --- numeric cleaning

if mc_numeric:
    # first and 99th percentile again for outliers
    caps = data_mixed[mc_numeric].quantile([0.01, 0.99])
    data_mixed[mc_numeric] = data_mixed[mc_numeric].clip(
        lower=caps.loc[0.01], upper=caps.loc[0.99], axis=1
    )

    # log transforming income again for less skew
    if "Annual Household income" in data_mixed.columns:
        data_mixed["Annual Household income"] = np.log1p(data_mixed["Annual Household income"])

    # imputing by median again
    data_mixed[mc_numeric] =data_mixed[mc_numeric].fillna(
        data_mixed[mc_numeric].median(numeric_only =True)
    )

# --- categorical cleaning

for c in mc_categorical:
    data_mixed[c] = data_mixed[c].astype("string").fillna("Missing")

# -------------- use gower distance since categorical ----------
# making sure everything is categorical plus a check
##this will tell which columns are categorical since gower is different for numeric v categorical
cat_mask = [c in mc_categorical for c in data_mixed.columns]

n = len(data_mixed)
if n > 12000:
    print(f"[WARN] Dataset has {n} rows. A dense {n}x{n} Gower matrix may be large in memory.")
D = gower.gower_matrix(data_mixed, cat_features = cat_mask)

# --- kmedoid evaluation ---

silh_score  = []
best = {"k": None, "score": -1, "labels": None}

print("\n[INFO] Evaluating K for K-Medoids (Gower):")
for k in K_trial:
    km = KMedoids(
        n_clusters=k,
        metric="precomputed",
        random_state=42,
        method="alternate"
    )
    labels = km.fit_predict(D)
    s = silhouette_score(D, labels, metric="precomputed")
    silh_score.append(s)
    print(f"K={k:2d} | silhouette={s:.3f}")
    if s > best["score"]:
        best = {"k": k, "score": s, "labels": labels}

print(f"\n Best K (K-Medoids Gower): K={best['k']} | silhouette={best['score']:.3f}")

# --- silhouette score vs. K

plt.figure(figsize=(6, 4))
plt.plot(list(K_trial), silh_score, marker='o')
plt.title("K-Medoids (Gower): Silhouette vs K")
plt.xlabel("K")
plt.ylabel("Silhouette Score")
plt.tight_layout()
plt.show()

data["clusters_kmedoids_gower"] = np.asarray(best["labels"], dtype=int) + 1

# --- running a forced k = 4 ---

Forcing_k = 4

km4 = KMedoids(
        n_clusters=Forcing_k,
        metric="precomputed",
        random_state=42,
        method="alternate"

)
labels_k4 = km4.fit_predict(D)
sil_k4 = silhouette_score(D, labels_k4, metric="precomputed")
print(f"\n Forced K = {Forcing_k} | silhouette = {sil_k4:.3f}")

data["clusters_kmedoids_gower_4"] = np.asarray(labels_k4, dtype=int) + 1

data.to_csv(Output_file,index=False)

print(f" Saved 'clusters_kmedoids_gower' (best K={best['k']}) and "
    f" 'clusters_kmedoids_gower_4' (forced k = 4) to: {Output_file}")