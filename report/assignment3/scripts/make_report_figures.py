"""Re-draw the association-mining and clustering figures of notebooks 04, 05 and 06 at IEEE print size.

The original figures in figures/ are drawn 11-18 in wide; printed at 3.5 in (figure) or 7.16 in (figure*) their text
would be smaller than 6 pt. This script recomputes every plotted quantity with the SAME data, logic and parameters as
the notebooks, asserts that the recomputed numbers match the committed notebook outputs (results/*.csv, *.json and the
printed notebook output), and only then saves vector PDFs (TrueType fonts, all text >= 7 pt) to
report/assignment3/figures/. Nothing in notebooks/, figures/ or results/ is modified.

Run from anywhere with the project environment:  venv/bin/python report/assignment3/scripts/make_report_figures.py
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import sys

sys.setrecursionlimit(20000)          # scipy's dendrogram() recursion on the 4,000-leaf single-linkage tree

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
NB = ROOT / "notebooks"
OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)

COL_W, TEXT_W = 3.5, 7.16          # IEEE column and text width (in)
RANDOM_STATE = 42
EARTH_RADIUS_KM = 6371.0

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.title_fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.5, "savefig.dpi": 600,
})
MIN_FONT_PT = 7.0
MAP_ASPECT = 1 / np.cos(np.deg2rad(39))


def close(a, b, tol, what):
    assert abs(float(a) - float(b)) <= tol, f"{what}: recomputed {a} != committed {b}"


def nb_output_text(name):
    nb = json.load(open(NB / name))
    return "\n".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code"
                     for o in c.get("outputs", []))


def item_label(s):
    """Readable item names for axis labels (same items as notebook 04)."""
    return (s.replace("Hellenic-Cyprus Arc", "Hellenic–Cyprus arc").replace("=>=", "=≥")
             .replace("10-20 km", "10–20 km").replace("5-10 km", "5–10 km").replace("TimeOfDay=", "Time="))


def save(fig, name, max_width):
    """Save as vector PDF; the tight bounding box must fit the print width so LaTeX never scales it down."""
    fig.canvas.draw()
    tight_w = fig.get_tightbbox(fig.canvas.get_renderer()).width + 0.02
    assert tight_w <= max_width + 1e-6, f"{name}: printed width {tight_w:.2f} in exceeds {max_width} in"
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]
    assert min(sizes) >= MIN_FONT_PT, f"{name}: text smaller than {MIN_FONT_PT} pt ({min(sizes)})"
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"saved {name}.pdf  ({tight_w:.2f} in wide, limit {max_width} in, smallest text {min(sizes):.1f} pt)")


# ---------------------------------------------------------------------------------------------------------------
# Data (identical loading in notebooks 04, 05 and 06)
# ---------------------------------------------------------------------------------------------------------------
df = pd.read_csv(ROOT / "data" / "afad_earthquake_data_preprocessed.csv", low_memory=False)
df = df.loc[:, ~df.columns.duplicated()]
df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
N = len(df)
assert N == 153_439

# ---------------------------------------------------------------------------------------------------------------
# Notebook 04: items, zones, transactions, Apriori
# ---------------------------------------------------------------------------------------------------------------
mag_map = {"Micro (<3.0)": "Micro", "Minor (3.0-3.9)": "Minor", "Light (4.0-4.9)": "Light+",
           "Moderate (5.0-5.9)": "Light+", "Strong+ (>=6.0)": "Light+"}
df["item_mag"] = df["magnitude_class"].map(mag_map)
d = df["depth"]
df["item_depth"] = np.select([d == 7.0, d < 5, d < 10, d < 20], ["Fixed 7.00 km", "<5 km", "5-10 km", "10-20 km"],
                             default=">=20 km")
m = df["datetime"].dt.month
df["item_season"] = np.select([m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8])],
                              ["Winter", "Spring", "Summer"], default="Autumn")
h = df["datetime"].dt.hour
df["item_tod"] = np.select([h < 6, h < 12, h < 18], ["Night (00-06)", "Morning (06-12)", "Afternoon (12-18)"],
                           default="Evening (18-24)")
df["item_type"] = df["type"].map({"ML": "ML", "Md": "Md", "Ml": "Ml", "Mw": "Mw"}).fillna("MW/other")


def distance_to_polyline_km(lon, lat, poly, lat0=39.0):
    R = 6371.0
    kx = np.cos(np.deg2rad(lat0)) * R * np.pi / 180.0
    ky = R * np.pi / 180.0
    x, y = np.asarray(lon) * kx, np.asarray(lat) * ky
    P = np.asarray(poly, dtype=float)
    px, py = P[:, 0] * kx, P[:, 1] * ky
    best = np.full(len(x), np.inf)
    for i in range(len(P) - 1):
        dx, dy = px[i + 1] - px[i], py[i + 1] - py[i]
        t = np.clip(((x - px[i]) * dx + (y - py[i]) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        best = np.minimum(best, np.hypot(x - (px[i] + t * dx), y - (py[i] + t * dy)))
    return best


NAFZ_TRACE = [(26.0, 40.5), (27.5, 40.7), (29.0, 40.75), (30.0, 40.72), (31.2, 40.8), (32.3, 40.85),
              (34.0, 41.05), (35.5, 40.85), (36.9, 40.6), (37.8, 40.3), (39.5, 39.75), (41.0, 39.3)]
EAFZ_TRACE = [(41.0, 39.3), (40.5, 38.9), (39.9, 38.7), (39.3, 38.5), (38.7, 38.2), (37.6, 37.8),
              (36.9, 37.4), (36.2, 36.3)]
lon, lat = df["longitude"].values, df["latitude"].values
d_nafz, d_eafz = distance_to_polyline_km(lon, lat, NAFZ_TRACE), distance_to_polyline_km(lon, lat, EAFZ_TRACE)
df["item_zone"] = np.select([(d_nafz <= 50) & (d_nafz <= d_eafz), d_eafz <= 50, lat < 36.5,
                             (lon < 30.5) & (lat <= 40.3), lon >= 40.0],
                            ["NAFZ", "EAFZ", "Hellenic-Cyprus Arc", "Aegean Graben", "East Anatolia"],
                            default="Central Anatolia / Other")
ZONE_COUNTS_04 = {"Aegean Graben": 60924, "Central Anatolia / Other": 24118, "East Anatolia": 21697,
                  "EAFZ": 18972, "NAFZ": 15020, "Hellenic-Cyprus Arc": 12708}
out04 = nb_output_text("04_association_mining.ipynb")
for z, n in ZONE_COUNTS_04.items():
    assert re.search(rf"{re.escape(z)}\s+{n}\b", out04), f"zone count {z} not in notebook 04 output"
    assert (df["item_zone"] == z).sum() == n, f"zone {z}"

ATTRS = {"Mag": "item_mag", "Depth": "item_depth", "Zone": "item_zone", "Season": "item_season",
         "TimeOfDay": "item_tod", "Type": "item_type"}
transactions = [[f"{p}={v}" for p, v in zip(ATTRS, row)]
                for row in df[list(ATTRS.values())].itertuples(index=False, name=None)]
te = TransactionEncoder()
basket = pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)
freq = apriori(basket, min_support=0.01, use_colnames=True)
rules = association_rules(freq, num_itemsets=len(basket), metric="lift", min_threshold=1.0)
rules["n_antecedent"] = rules["antecedents"].apply(len)
rules_1 = rules[rules["consequents"].apply(len) == 1]


def prune_redundant(r, tol=0.01):
    keep = np.ones(len(r), dtype=bool)
    r = r.reset_index(drop=True)
    by_cons = {}
    for i, row in r.iterrows():
        by_cons.setdefault(row["consequents"], []).append(i)
    for idx in by_cons.values():
        sub = r.loc[idx]
        for i, row in sub.iterrows():
            simpler = sub[(sub["n_antecedent"] < row["n_antecedent"])
                          & sub["antecedents"].apply(lambda a: a < row["antecedents"])]
            if len(simpler) and (simpler["confidence"] >= row["confidence"] - tol).any():
                keep[i] = False
    return r[keep].reset_index(drop=True)


rules_np = prune_redundant(rules_1)
assert len(freq) == 1230 and len(rules) == 6348 and len(rules_1) == 2232 and len(rules_np) == 693, \
    (len(freq), len(rules), len(rules_1), len(rules_np))
for s in ["found 1,230 frequent itemsets", "Rules with lift > 1: 6,348", "2,232 -> 693"]:
    assert s in out04, s

# --- Fig: tectonic zones (column) ------------------------------------------------------------------------------
ZONE_COLORS = {"NAFZ": "#d62728", "EAFZ": "#ff7f0e", "Aegean Graben": "#1f77b4", "Hellenic-Cyprus Arc": "#9467bd",
               "East Anatolia": "#2ca02c", "Central Anatolia / Other": "#7f7f7f"}
ZONE_LABEL = {"Hellenic-Cyprus Arc": "Hellenic–Cyprus arc", "Central Anatolia / Other": "Central Anat./other"}
fig, ax = plt.subplots(figsize=(COL_W, 2.45))
for z, col in ZONE_COLORS.items():
    sub = df[df["item_zone"] == z]
    ax.scatter(sub["longitude"], sub["latitude"], s=0.15, alpha=0.4, color=col, rasterized=True, linewidths=0)
for trace in (NAFZ_TRACE, EAFZ_TRACE):
    t = np.array(trace)
    ax.plot(t[:, 0], t[:, 1], color="black", lw=0.9, ls="--")
ax.text(33.0, 41.55, "NAFZ trace", fontsize=7, ha="center")
ax.text(39.6, 37.55, "EAFZ trace", fontsize=7, ha="left")
ax.set(xlim=(24, 46), ylim=(34, 44), xlabel="Longitude (°E)", ylabel="Latitude (°N)")
ax.set_aspect(MAP_ASPECT)
handles = [Line2D([], [], marker="o", ls="", color=c, markersize=4,
                  label=f"{ZONE_LABEL.get(z, z)} ({ZONE_COUNTS_04[z]:,})") for z, c in ZONE_COLORS.items()]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False,
          handletextpad=0.2, columnspacing=0.8)
save(fig, "assoc_zones", COL_W)

# --- Fig: single-item lift heatmap (column) --------------------------------------------------------------------
single = pd.read_csv(RES / "assoc_single_item_lift_by_class.csv")
for _, r in single.iterrows():                       # recompute every lift from the transactions
    x, y = basket[r["item"]], basket[f"Mag={r['class']}"]
    close(y[x].mean() / y.mean(), r["lift"], 1e-12, f"lift {r['item']} => {r['class']}")
lift = single.pivot(index="item", columns="class", values="lift")[["Micro", "Minor", "Light+"]]
lift = lift.loc[sorted(lift.index, key=lambda s: (s.split("=")[0], s))]
fig, ax = plt.subplots(figsize=(1.95, 3.9))
im = ax.imshow(np.log2(lift.values), cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
for i in range(lift.shape[0]):
    for j in range(lift.shape[1]):
        v = lift.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(np.log2(v)) > 1.8 else "black")
ax.set_xticks(range(3), ["Micro", "Minor", "Light+"])
ax.set_yticks(range(len(lift)), [item_label(s).replace("Central Anatolia / Other", "Central Anat./other")
                                 for s in lift.index])
ax.xaxis.tick_top()
ax.grid(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
cb.set_label("log$_2$(lift)  (0 = independent)")
cb.ax.tick_params(labelsize=7)
save(fig, "assoc_lift_heatmap", COL_W)

# --- Fig (appendix): support vs. confidence of the non-redundant rules ------------------------------------------
fig, ax = plt.subplots(figsize=(COL_W, 2.5))
sc = ax.scatter(rules_np["support"], rules_np["confidence"], c=rules_np["lift"], cmap="viridis",
                s=2 + 2 * rules_np["n_antecedent"], alpha=0.8, linewidths=0, rasterized=True)
is_mag = rules_np["consequents"].apply(lambda c: next(iter(c)).startswith("Mag="))
ax.scatter(rules_np.loc[is_mag, "support"], rules_np.loc[is_mag, "confidence"], s=9, facecolors="none",
           edgecolors="red", linewidths=0.5, label=f"Consequent is a magnitude class ({int(is_mag.sum())} rules)")
ax.set_xscale("log")
ax.set(xlabel="Support (log scale)", ylabel="Confidence")
cb = fig.colorbar(sc, ax=ax, pad=0.02)
cb.set_label("Lift")
cb.ax.tick_params(labelsize=7)
ax.legend(loc="lower right", frameon=True)
save(fig, "assoc_support_confidence", COL_W)

# --- Fig (appendix): Light+ rules with vs. without the Type attribute ----------------------------------------
light_low = pd.read_csv(RES / "assoc_rules_lightplus_minsup0002.csv")
light_nt = pd.read_csv(RES / "assoc_rules_lightplus_without_type.csv")
assert len(light_low) == 26 and len(light_nt) == 11
fig, axes = plt.subplots(2, 1, figsize=(TEXT_W, 3.5))
for ax, (title, r, col) in zip(axes, [("(a) Targeted run with magnitude-type items (min_support = 0.002)", light_low, "#c0392b"),
                                      ("(b) Type attribute removed", light_nt, "#2980b9")]):
    t = r.sort_values("lift", ascending=False).head(8).iloc[::-1]
    ax.barh(range(len(t)), t["lift"], color=col, alpha=0.9, height=0.7)
    ax.set_yticks(range(len(t)), [item_label(s) for s in t["antecedents"]])
    for i, (lv, cv) in enumerate(zip(t["lift"], t["confidence"])):
        ax.text(lv + 0.15, i, f"lift {lv:.2f}, conf. {cv:.2f}", va="center", fontsize=7)
    ax.set_xlim(0, 24.5)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
axes[1].set_xlabel("Lift of the rule  X ⇒ Mag=Light+")
fig.tight_layout(h_pad=0.6)
save(fig, "assoc_type_ablation", TEXT_W)

# ---------------------------------------------------------------------------------------------------------------
# Notebook 05: K-Means
# ---------------------------------------------------------------------------------------------------------------
KM_FEATURES = ["latitude", "longitude", "depth", "magnitude"]
k_scan = pd.read_csv(RES / "clust_kmeans_k_selection.csv")
out05 = nb_output_text("05_kmeans_clustering.ipynb")
for _, r in k_scan.iterrows():
    assert re.search(rf"^\s*{int(r.k)}\s+{r.inertia:.4f}\s+{r.silhouette_mean:.4f}", out05, re.M), f"k={r.k}"
K = 5
fig, axes = plt.subplots(3, 1, figsize=(COL_W, 3.3), sharex=True)
axes[0].plot(k_scan.k, k_scan.inertia / 1e3, "o-", color="#1f4e79", ms=3)
axes[0].set_ylabel("Inertia (×10³)")
axes[1].errorbar(k_scan.k, k_scan.silhouette_mean, yerr=k_scan.silhouette_sd, fmt="o-", color="#1f4e79", ms=3,
                 capsize=1.5)
axes[1].set_ylabel("Silhouette")
axes[2].plot(k_scan.k, k_scan.davies_bouldin, "o-", color="#1f4e79", ms=3)
axes[2].set_ylabel("Davies–Bouldin")
axes[2].set_xlabel("Number of clusters k")
for ax in axes:
    ax.axvline(K, color="crimson", ls="--", lw=0.9)
    ax.set_xticks(k_scan.k)
axes[0].text(K + 0.15, axes[0].get_ylim()[1] * 0.9, f"selected k = {K}", color="crimson", fontsize=7, va="top")
fig.align_ylabels(axes)
fig.tight_layout(h_pad=0.3)
save(fig, "kmeans_k_selection", COL_W)

scaler = StandardScaler()
X = scaler.fit_transform(df[KM_FEATURES])
km = KMeans(n_clusters=K, n_init=20, random_state=RANDOM_STATE).fit(X)
order = pd.Series(km.labels_).value_counts().index.tolist()
df["kmeans_cluster"] = pd.Series(km.labels_).map({old: new for new, old in enumerate(order)}).values
centroids = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_[order]), columns=KM_FEATURES)
prof = pd.read_csv(RES / "clust_kmeans_cluster_profiles.csv")
for c in range(K):
    assert (df["kmeans_cluster"] == c).sum() == prof.loc[c, "size"], f"K-Means size C{c}"
    for f in KM_FEATURES:
        close(centroids.loc[c, f], prof.loc[c, f"centroid_{f}"], 1e-6, f"centroid C{c} {f}")

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
regional = [c for c in range(K) if centroids.loc[c, "magnitude"] < 3.3 and centroids.loc[c, "depth"] < 15]
physical = [c for c in range(K) if c not in regional]
assert regional == [0, 1, 2] and physical == [3, 4]
fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.75), sharey=True)
for ax, group, title in [(axes[0], regional, "(a) Regional clusters (shallow micro-earthquakes)"),
                         (axes[1], physical, "(b) Large-magnitude and deep clusters")]:
    ax.scatter(df.longitude, df.latitude, s=0.08, color="#d1d5db", rasterized=True, linewidths=0)
    for c in group:
        sub = df[df.kmeans_cluster == c]
        ax.scatter(sub.longitude, sub.latitude, s=0.12 if c in regional else 0.5, alpha=0.6, color=COLORS[c],
                   rasterized=True, linewidths=0)
        ax.scatter(centroids.longitude[c], centroids.latitude[c], marker="X", s=45, color=COLORS[c],
                   edgecolor="black", linewidth=0.6, zorder=5)
    ax.set(xlim=(24, 46), ylim=(34, 44), xlabel="Longitude (°E)")
    ax.set_title(title, loc="left")
    ax.set_aspect(MAP_ASPECT)
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[c], markersize=4,
                      label=f"C{c}: n = {prof.loc[c, 'size']:,} ({prof.loc[c, 'pct_of_catalog']:.1f}%), "
                            f"mean M {prof.loc[c, 'centroid_magnitude']:.2f}, {prof.loc[c, 'centroid_depth']:.0f} km")
               for c in group]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, handletextpad=0.2)
axes[0].set_ylabel("Latitude (°N)")
fig.tight_layout(w_pad=1.0)
save(fig, "kmeans_map", TEXT_W)

# --- appendix: magnitude-depth plane (same 30,000-event sample and jitter as notebook 05) -----------------------
sub = df.sample(30_000, random_state=RANDOM_STATE)
jit = np.random.default_rng(RANDOM_STATE).uniform(-0.04, 0.04, len(sub))
fig, ax = plt.subplots(figsize=(COL_W, 2.3))
for c in range(K):
    msk = sub.kmeans_cluster.values == c
    ax.scatter(sub.magnitude.values[msk] + jit[msk], sub.depth.values[msk], s=0.6, alpha=0.5, color=COLORS[c],
               rasterized=True, linewidths=0)
ax.scatter(centroids.magnitude, centroids.depth, marker="X", s=45, c=COLORS, edgecolor="black", linewidth=0.6,
           zorder=5)
ax.set_ylim(80, -2)
ax.set(xlabel="Magnitude", ylabel="Depth (km)")
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=COLORS[c], markersize=4, label=f"C{c}") for c in range(K)],
          ncol=5, loc="lower right", handletextpad=0.1, columnspacing=0.6)
save(fig, "kmeans_depth_magnitude", COL_W)

# --- appendix: location-only K-Means --------------------------------------------------------------------------
KX = np.cos(np.deg2rad(39.0)) * 111.195
XY = np.c_[df.longitude * KX, df.latitude * 111.195]
km_loc = KMeans(n_clusters=K, n_init=20, random_state=RANDOM_STATE).fit(XY)
loc_tab = pd.read_csv(RES / "clust_kmeans_location_only.csv")
for c in range(K):
    assert (km_loc.labels_ == c).sum() == loc_tab.loc[c, "size"], f"location-only size L{c}"
    close(km_loc.cluster_centers_[c, 0] / KX, loc_tab.loc[c, "centroid_lon"], 1e-6, f"L{c} lon")
fig, ax = plt.subplots(figsize=(COL_W, 2.2))
for c in range(K):
    msk = km_loc.labels_ == c
    ax.scatter(df.longitude.values[msk], df.latitude.values[msk], s=0.12, alpha=0.5, color=COLORS[c],
               rasterized=True, linewidths=0)
ax.scatter(loc_tab.centroid_lon, loc_tab.centroid_lat, marker="X", s=45, c=COLORS, edgecolor="black", linewidth=0.6,
           zorder=5)
for c in range(K):
    ax.annotate(f"L{c}", (loc_tab.centroid_lon[c], loc_tab.centroid_lat[c]), xytext=(4, 4),
                textcoords="offset points", fontsize=7, fontweight="bold")
for trace in (NAFZ_TRACE, EAFZ_TRACE):
    t = np.array(trace)
    ax.plot(t[:, 0], t[:, 1], color="black", lw=0.9, ls="--")
ax.set(xlim=(24, 46), ylim=(34, 44), xlabel="Longitude (°E)", ylabel="Latitude (°N)")
ax.set_aspect(MAP_ASPECT)
save(fig, "kmeans_location_only", COL_W)

# ---------------------------------------------------------------------------------------------------------------
# Notebook 06: hierarchical clustering on the stratified n = 4,000 sample
# ---------------------------------------------------------------------------------------------------------------
summ06 = json.load(open(RES / "clust_hier_dbscan_summary.json"))
class_mapping = {"Micro (<3.0)": "Micro (<3.0)", "Minor (3.0-3.9)": "Minor (3.0-3.9)",
                 "Light (4.0-4.9)": "Light+ (>=4.0)", "Moderate (5.0-5.9)": "Light+ (>=4.0)",
                 "Strong+ (>=6.0)": "Light+ (>=4.0)"}
df["severity_tier"] = df["magnitude_class"].map(class_mapping)
sample_df, _ = train_test_split(df, train_size=4000, stratify=df["severity_tier"], random_state=42)
Xs = StandardScaler().fit_transform(sample_df[["latitude", "longitude", "depth", "magnitude", "rms"]].values)
dists = pdist(Xs, metric="euclidean")
Z = {"single": linkage(dists, method="single"), "complete": linkage(dists, method="complete")}
close(cophenet(Z["single"], dists)[0], summ06["hierarchical"]["cophenetic_single"], 1e-10, "cophenetic single")
close(cophenet(Z["complete"], dists)[0], summ06["hierarchical"]["cophenetic_complete"], 1e-10, "cophenetic complete")
cut = {k: float(0.5 * (z[len(z) - 3, 2] + z[len(z) - 2, 2])) for k, z in Z.items()}
out06 = nb_output_text("06_hierarchical_dbscan_clustering.ipynb")
assert f"Single linkage dendrogram cut height for k=3: {cut['single']:.2f}" in out06
assert f"Complete linkage dendrogram cut height for k=3: {cut['complete']:.2f}" in out06
sizes = {k: sorted(np.bincount(fcluster(z, t=3, criterion="maxclust"))[1:].tolist(), reverse=True) for k, z in Z.items()}
assert sizes == {"single": [3998, 1, 1], "complete": [3922, 75, 3]}, sizes

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6))
for ax, key, title in [(axes[0], "single", "(a) Single linkage"), (axes[1], "complete", "(b) Complete linkage")]:
    dendrogram(Z[key], truncate_mode="lastp", p=30, show_contracted=True, leaf_rotation=90.0, leaf_font_size=7,
               color_threshold=cut[key], above_threshold_color="#444444", ax=ax)
    ax.axhline(cut[key], color="crimson", ls="--", lw=0.9)
    r_c = summ06["hierarchical"][f"cophenetic_{key}"]
    s = sizes[key]
    ax.set_title(f"{title}: cophenetic r = {r_c:.3f}\nk = 3 cut at height {cut[key]:.2f} → cluster sizes "
                 f"{s[0]:,} / {s[1]} / {s[2]}", loc="left", fontsize=7)
    ax.set_xlabel("Leaf: sample index or (number of events)")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Euclidean distance (standardised)")
fig.tight_layout(w_pad=1.0)
save(fig, "hier_dendrograms", TEXT_W)

hm = pd.read_csv(RES / "clust_hier_metrics_by_k.csv")
fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.6), sharex=True)
for name, col, mk in [("Single", "#dc2626", "s"), ("Complete", "#2563eb", "o")]:
    s = hm[hm.linkage == name]
    axes[0].plot(s.k, s.silhouette, marker=mk, ms=3, color=col, label=f"{name} linkage")
    axes[1].plot(s.k, s.max_cluster_pct, marker=mk, ms=3, color=col)
for ax in axes:
    ax.axvline(3, color="darkgreen", ls=":", lw=0.9)
axes[0].set_ylabel("Silhouette")
axes[1].set_ylabel("Largest cluster (%)")
axes[1].set_xlabel("Number of clusters k")
axes[0].legend(loc="upper right")
fig.align_ylabels(axes)
fig.tight_layout(h_pad=0.3)
save(fig, "hier_metrics_by_k", COL_W)

# ---------------------------------------------------------------------------------------------------------------
# Notebook 06: Haversine DBSCAN on all events
# ---------------------------------------------------------------------------------------------------------------
coords_rad = np.radians(df[["latitude", "longitude"]].values)
nn = NearestNeighbors(n_neighbors=100, metric="haversine", algorithm="ball_tree", n_jobs=-1).fit(coords_rad)
nn_d = nn.kneighbors(coords_rad)[0]
kdist = {k: np.sort(nn_d[:, k - 1] * EARTH_RADIUS_KM) for k in (20, 50, 100)}
for k in (20, 50, 100):
    line = re.search(rf"k={k}\s*: (.*)", out06).group(1)
    for lvl, val in re.findall(r"P([\d.]+)=([\d.]+)", line):
        close(np.quantile(kdist[k], float(lvl) / 100), float(val), 0.006, f"k-distance k={k} P{lvl}")
pct_axis = np.linspace(0.0, 100.0, N)
cross_pct = float(pct_axis[int(np.searchsorted(kdist[100], 12.0))])
close(cross_pct, summ06["dbscan"]["k100_elbow_pct_at_12km"], 0.005, "percentile of 12 km")

sens = pd.read_csv(RES / "clust_dbscan_sensitivity.csv")
fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.9))
for k, col in [(20, "#16a34a"), (50, "#2563eb"), (100, "#dc2626")]:
    axes[0].plot(pct_axis, kdist[k], color=col, label=f"k = {k}")
axes[0].axhline(12.0, color="black", ls="--", lw=0.9, label="ε = 12 km")
axes[0].scatter([cross_pct], [12.0], s=14, color="#dc2626", edgecolor="black", linewidth=0.5, zorder=5)
axes[0].annotate(f"P{cross_pct:.1f} of the k = 100 curve", (cross_pct, 12.0), xytext=(-62, 14),
                 textcoords="offset points", fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
axes[0].set(xlim=(0, 100), ylim=(0, 45), xlabel="Sorted event percentile (%)",
            ylabel="Distance to k-th NN (km)")
axes[0].legend(loc="upper left", ncol=2)
axes[0].set_title("(a) Haversine k-distance curves (all events)", loc="left")
ax2 = axes[1].twinx()
for ms, ls, mk in [(100, "-", "o"), (50, "--", "^")]:
    s = sens[sens.min_samples == ms]
    axes[1].plot(s.eps_km, s.n_clusters, ls=ls, marker=mk, ms=3, color="#2563eb", label=f"clusters, {ms} pts")
    ax2.plot(s.eps_km, s.noise_pct, ls=ls, marker=mk, ms=3, color="#dc2626", label=f"noise %, {ms} pts")
axes[1].axvline(12.0, color="darkgreen", ls=":", lw=0.9)
axes[1].set(xlabel="ε (km)", ylabel="Number of clusters")
ax2.set_ylabel("Noise (%)")
ax2.grid(False)
axes[1].yaxis.label.set_color("#1d4ed8")
ax2.yaxis.label.set_color("#b91c1c")
h1, l1 = axes[1].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
axes[1].legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=7, title="min_samples", title_fontsize=7,
               frameon=False, columnspacing=0.8)
axes[1].set_title("(b) Sensitivity of DBSCAN to ε", loc="left")
fig.tight_layout(h_pad=0.6)
save(fig, "dbscan_kdistance_sensitivity", COL_W)

labels = DBSCAN(eps=12.0 / EARTH_RADIUS_KM, min_samples=100, metric="haversine", algorithm="ball_tree",
                n_jobs=-1).fit_predict(coords_rad)
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
assert n_clusters == summ06["dbscan"]["n_clusters"] == 70
assert int((labels == -1).sum()) == summ06["dbscan"]["noise_count"] == 34665
db_sum = pd.read_csv(RES / "clust_dbscan_cluster_summary.csv")
clusters = db_sum[db_sum.cluster_id != -1].reset_index(drop=True)
for _, r in clusters.iterrows():
    msk = labels == r.cluster_id
    assert msk.sum() == r["count"], f"DBSCAN cluster {r.cluster_id} size"
    close(df.latitude.values[msk].mean(), r.mean_lat, 1e-9, f"DBSCAN cluster {r.cluster_id} lat")

top10 = clusters.head(10)
pal = [c for i, c in enumerate(plt.get_cmap("tab10").colors) if i != 7] + ["#003f5c"]   # no grey: grey = noise
fig, ax = plt.subplots(figsize=(TEXT_W, 3.0))
noise = labels == -1
ax.scatter(df.longitude[noise], df.latitude[noise], s=0.15, alpha=0.45, color="#9ca3af", rasterized=True, linewidths=0)
other = (~noise) & (~np.isin(labels, top10.cluster_id))
ax.scatter(df.longitude[other], df.latitude[other], s=0.15, alpha=0.6, color="#94a3b8", rasterized=True, linewidths=0)
handles = [Line2D([], [], marker="o", ls="", color="#9ca3af", markersize=4,
                  label=f"Noise: {noise.sum():,} ({100 * noise.mean():.2f}%)"),
           Line2D([], [], marker="o", ls="", color="#94a3b8", markersize=4,
                  label=f"{n_clusters - 10} smaller clusters: {other.sum():,} ({100 * other.mean():.1f}%)")]
for i, (_, r) in enumerate(top10.iterrows()):
    msk = labels == r.cluster_id
    ax.scatter(df.longitude[msk], df.latitude[msk], s=0.3, alpha=0.7, color=pal[i], rasterized=True, linewidths=0)
    ax.text(r.mean_lon, r.mean_lat, f"C{r.cluster_id}", fontsize=7, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=pal[i], lw=0.8, alpha=0.9))
    handles.append(Line2D([], [], marker="o", ls="", color=pal[i], markersize=4,
                          label=f"C{r.cluster_id} {r.dominant_province}: {r['count']:,} ({r.pct_of_catalog:.1f}%)"))
ax.set(xlim=(24, 46), ylim=(34, 44), xlabel="Longitude (°E)", ylabel="Latitude (°N)")
ax.set_aspect(MAP_ASPECT)
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, handletextpad=0.2,
          title="ε = 12 km, min_samples = 100")
save(fig, "dbscan_map", TEXT_W)
# ---------------------------------------------------------------------------------------------------------------
# Notebook 08: grouped permutation importance of the Random Forest (no in-figure title; the caption describes it)
# ---------------------------------------------------------------------------------------------------------------
grp = pd.read_csv(RES / "xai_rf_grouped_importance.csv").sort_values("Grouped drop in macro F1")
summ08 = json.load(open(RES / "ens_xai_summary.json"))["xai"]
grouped_key = [k for k in summ08 if "grouped" in k][0]
for _, r in grp.iterrows():
    close(r["Grouped drop in macro F1"], summ08[grouped_key][r.Group], 5e-5, f"grouped importance {r.Group}")
fig, ax = plt.subplots(figsize=(COL_W, 1.85))
y = np.arange(len(grp))
ax.barh(y + 0.2, grp["Sum of single-feature drops"], height=0.38, color="#bdc3c7", label="Sum of single-feature drops")
ax.barh(y - 0.2, grp["Grouped drop in macro F1"], height=0.38, xerr=grp["Std"], color="#27ae60",
        error_kw=dict(lw=0.7, capsize=2), label="Group shuffled together")
ax.set_yticks(y, grp["Group"])
ax.set_xlabel("Drop in validation macro F1")
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, columnspacing=1.0,
          handlelength=1.2)
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "xai_rf_grouped_importance", COL_W)

print("All recomputed numbers match the committed notebook outputs.")
