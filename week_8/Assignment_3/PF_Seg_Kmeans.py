# --- Files ---

Input_file = "C:/Users/auria/OneDrive/Desktop/visual_data_exploration/week_8/Assignment_3/data/xyz_mobile_data.csv"
Output_file = "clustered_xyz_mobile_data.csv"

# --- libraries ---

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# --- loading in data ---

data = pd.read_csv(Input_file)

K_trial = range(2,15) #this will try the range 2-14
scaler = StandardScaler()

numeric_features = [
    "Engagement_score"
    ,"Tech_literacy_score"
    ,"Average_monthly_data_usage"
    ,"Telecom provider tenure"
    ,"Voice_service_usage_clean"
    ,"Streaming hours"
    ,"Annual Household income"
    ,"Debt to income ratio"
]

data_numeric_only = data[numeric_features].copy()

#capping between 1st and 99th percentile so outliers don't skew k means

perc_caps = data_numeric_only.quantile([0.01, 0.99])
data_numeric_only = data_numeric_only.clip(lower=perc_caps.loc[0.01]
                                   , upper=perc_caps.loc[0.99], axis=1)

#annual income should for sure be log transforms since it will have a much larger magnitude
#this will also be better for clustering
if "Annual Household income" in data_numeric_only.columns:
    data_numeric_only["Annual Household income"] = np.log1p(data_numeric_only["Annual Household income"])

# we are going to impute using the median since some columns have lots of missing values

data_numeric_only = data_numeric_only.fillna(data_numeric_only.median(numeric_only = True))

#scalling the numeric dataset

scaled = scaler.fit_transform(data_numeric_only)

# --- metrics ---

inertias = []
silhouettes = []

print("\n[INFO] Evaluating K values...")

# --- k evaluation ---

for k in K_trial:
    kmeans =  KMeans(n_clusters=k, n_init=20, random_state= 42)
    labels = kmeans.fit_predict(scaled)

    inertia = kmeans.inertia_
    sil_score = silhouette_score(scaled, labels)

    inertias.append(inertia)
    silhouettes.append(sil_score)

    print(f"K={k} | Inertia={inertia:.0f} | Silhouette={sil_score:.3f}")

# --- inertia vs  K  ---

plt.figure(figsize=(12, 5))

#left
plt.subplot(1, 2, 1)  # First plot (left side)
plt.plot(K_trial, inertias, marker='o')
plt.title("Elbow Method")
plt.xlabel("K")
plt.ylabel("Inertia")

# --- silhouette score vs. K. High silhouette score  ---
#right
plt.subplot(1, 2, 2)  # Second plot (right side)
plt.plot(K_trial, silhouettes, marker='o', color='green')
plt.title("Silhouette Score")
plt.xlabel("K")
plt.ylabel("Score")

plt.tight_layout()
plt.show()

# --- use  Silhouette to find the best k ---

best_k = K_trial[np.argmax(silhouettes)]
print(f"\n Best K = {best_k} based on highest silhouette score ({max(silhouettes):.3f})")

# --- k fit and labels ---

k_final  = KMeans(n_clusters=best_k, n_init=20, random_state=42)
labels_final = k_final.fit_predict(scaled)

data["clusters_by_kmeans"] = labels_final + 1

# --- running a forced k = 4 ---

Forcing_k = 4
k_forced = KMeans(n_clusters=Forcing_k, n_init=20, random_state=42)
labels_forced = k_forced.fit_predict(scaled)
print(f"\n Forced K={Forcing_k} done.")

data["clusters_by_kmeans_4"] = labels_forced + 1

# --- saving the results as a csv ---

data.to_csv(Output_file,index=False)

print(f" Saved clustered file (best k = {best_k} and forced k = 4) to: {Output_file}")