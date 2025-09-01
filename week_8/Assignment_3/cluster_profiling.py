import pandas as pd

CSV_PATH = "clustered_xyz_mobile_data.csv"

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
    ,"town_size_updated",
]

cluster_cols = [
    "clusters_by_kmeans"
    ,"clusters_by_kmeans_4"
    ,"clusters_kmedoids_gower"
    ,"clusters_kmedoids_gower_4"]

cluster_data = pd.read_csv(CSV_PATH)

def profile_numeric_means(cluster_data, cluster_col, numeric_cols):

    return (
        cluster_data.groupby(cluster_col)[numeric_cols]
          .mean(numeric_only=True)
          .round(2)
          .reset_index()
    )

def profile_categorical_props(cluster_data, cluster_col, cat_cols):

    frames = []
    for c in cat_cols:

        counts = (
            cluster_data.groupby([cluster_col, c]).size()
            .to_frame("count")
            .reset_index()
        )

        counts["proportion"] = counts["count"] / counts.groupby(cluster_col)["count"].transform("sum")

        counts["feature"] = c
        counts.rename(columns={c: "category"}, inplace=True)
        props = counts[[cluster_col, "feature", "category", "proportion"]].copy()
        props["proportion"] = props["proportion"].round(2)
        frames.append(props)

    return pd.concat(frames, ignore_index=True)

# --- running profiling ---

all_num_tables, all_cat_tables = [], []

for col in cluster_cols:
    print(f"\n================  Profiling: {col}  ================\n")

    num_tbl = profile_numeric_means(cluster_data
                                    , col
                                    , mc_numeric)
    print("Numeric means by cluster:")
    print(num_tbl.to_string(index=False))

    cat_tbl = profile_categorical_props(cluster_data
                                        , col
                                        , mc_categorical)
    print("\nCategorical proportions by cluster (first 20 rows):")
    print(cat_tbl.head(20).to_string(index=False))


    num_tbl.to_csv(f"profile_numeric__{col}.csv"
                   , index = False)
    cat_tbl.to_csv(f"profile_categorical__{col}.csv"
                   , index = False)


    num_tbl_ins = num_tbl.copy(); num_tbl_ins.insert(0
                                                     , "cluster_method"
                                                     , col)
    all_num_tables.append(num_tbl_ins)

    cat_tbl_ins = cat_tbl.copy(); cat_tbl_ins.insert(0
                                                     , "cluster_method"
                                                     , col)
    all_cat_tables.append(cat_tbl_ins)

# ---------- Combined exports ----------

pd.concat(all_num_tables, ignore_index = True).to_csv("profile_numeric__ALL.csv", index = False)
pd.concat(all_cat_tables, ignore_index = True).to_csv("profile_categorical__ALL.csv", index = False)

print("\n Profiling complete. CSVs written:")
print(" - profile_numeric__<cluster_col>.csv and profile_numeric__ALL.csv")
print(" - profile_categorical__<cluster_col>.csv and profile_categorical__ALL.csv")




# ---------- HELPER SECTION ----------


# A) Top numeric differentiators per cluster
def top_numeric_diffs(cluster_data, cluster_col, numeric_cols, topn=3):
    overall = cluster_data[numeric_cols].mean(numeric_only=True)
    by_cluster = cluster_data.groupby(cluster_col)[numeric_cols].mean(numeric_only=True)
    z = ((by_cluster - overall) / cluster_data[numeric_cols].std(numeric_only=True)).round(2)
    summaries = {}
    for cl in z.index:
        s = z.loc[cl].sort_values(ascending=False)
        summaries[cl] = {
            "high_vs_avg": s.head(topn).to_dict(),
            "low_vs_avg": s.tail(topn).to_dict()
        }
    return summaries

diffs = top_numeric_diffs(cluster_data, "clusters_kmedoids_gower_4", mc_numeric, topn=3)
print("\nTop numeric differentiators (z-scores) for K-Medoids K=4:")
for cl, d in diffs.items():
    print(f"\nCluster {cl}:")
    print("  Higher than avg:", d["high_vs_avg"])
    print("  Lower than avg :", d["low_vs_avg"])


# B) Alignment table between two clusterings
def alignment_table(cluster_data, col_a, col_b):
    return pd.crosstab(cluster_data[col_a], cluster_data[col_b], normalize="index").round(2)

print("\nAlignment: KMeans_4 vs KMedoids_4")
print(alignment_table(cluster_data, "clusters_by_kmeans_4", "clusters_kmedoids_gower_4"))


# C) Sample rows from each cluster (for quick spot-check)
def sample_rows(cluster_data, cluster_col, n=3):
    out = {}
    for cl in sorted(cluster_data[cluster_col].unique()):
        out[cl] = cluster_data[cluster_data[cluster_col]==cl].sample(
            min(n, (cluster_data[cluster_col]==cl).sum()), random_state=42
        )
    return out

samples = sample_rows(cluster_data, "clusters_kmedoids_gower_4", n=3)
print("\nExample rows for K-Medoids K=4 clusters:")
for cl, samp in samples.items():
    print(f"\nCluster {cl}:")
    print(samp[mc_numeric + mc_categorical].head().to_string(index=False))


# ---------- Z SCORES FOR PROFILING SECTION ----------

def zscore_matrix(cluster_data, cluster_col, numeric_cols):
    overall_mean = cluster_data[numeric_cols].mean(numeric_only=True)
    overall_std  = cluster_data[numeric_cols].std(numeric_only=True).replace(0, 1)
    by_cluster   = cluster_data.groupby(cluster_col)[numeric_cols].mean(numeric_only=True)
    z = (by_cluster - overall_mean) / overall_std
    return z.round(2)

def top_diffs_long(cluster_data, cluster_col, numeric_cols, topn=3):
    z = zscore_matrix(cluster_data, cluster_col, numeric_cols)
    rows = []
    for cl in z.index:
        s = z.loc[cl].sort_values(key=lambda x: x.abs(), ascending=False)
        top = s.head(topn)
        for feat, zval in top.items():
            rows.append({
                "cluster": cl,
                "feature": feat,
                "z_score": round(float(zval), 2),
                "direction": "above" if zval > 0 else "below",
            })
    return pd.DataFrame(rows, columns=["cluster","feature","z_score","direction"])

CLUSTER_COL = "clusters_kmedoids_gower_4"

z_wide = zscore_matrix(cluster_data, CLUSTER_COL, mc_numeric)
z_wide.to_csv(f"zscore_heatmap__{CLUSTER_COL}.csv")

z_long = (
    z_wide
    .reset_index()
    .melt(id_vars=[CLUSTER_COL], var_name="Feature", value_name="Z_Score")
    .rename(columns={CLUSTER_COL: "Cluster"})
)
z_long.to_csv(f"zscore_heatmap_long__{CLUSTER_COL}.csv", index=False)

topN = top_diffs_long(cluster_data, CLUSTER_COL, mc_numeric, topn=3)
topN.to_csv(f"top_diffs_numeric__{CLUSTER_COL}.csv", index=False)

print(f"Saved: zscore_heatmap__{CLUSTER_COL}.csv")
print(f"Saved: zscore_heatmap_long__{CLUSTER_COL}.csv")
print(f"Saved: top_diffs_numeric__{CLUSTER_COL}.csv")

print("\nTop 3 differentiators per cluster (z-scores):")
for cl in sorted(topN['cluster'].unique()):
    sub = topN[topN['cluster']==cl].sort_values("z_score", key=lambda x: x.abs(), ascending=False)
    items = [f"{r.feature} (z={r.z_score:+.2f}, {r.direction})" for r in sub.itertuples()]
    print(f"Cluster {cl}: " + "; ".join(items))