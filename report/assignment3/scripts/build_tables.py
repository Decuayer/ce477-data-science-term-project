"""Single source of truth for every number in the Assignment #3 report.

Reads results/*.csv and *.json (and, where a number exists only as printed notebook output, the committed notebook
JSON) and writes
    generated/numbers.tex   one macro per number used in the text
    generated/tab_*.tex     every results table as a booktabs tabular
Rounding: 3 decimals for scores, 2 for percentages, \\num{} for counts (thousands separators).
Run:  venv/bin/python report/assignment3/scripts/build_tables.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES, NB = ROOT / "results", ROOT / "notebooks"
GEN = Path(__file__).resolve().parents[1] / "generated"
GEN.mkdir(exist_ok=True)

MACROS = {}
FROM_NOTEBOOK = []          # macros whose value is parsed from printed notebook output (reported in the PR)


def M(name, value, notebook=None):
    assert re.fullmatch(r"[A-Za-z]+", name), f"macro name must be letters only: {name}"
    assert name not in MACROS, f"duplicate macro {name}"
    MACROS[name] = str(value)
    if notebook:
        FROM_NOTEBOOK.append((name, notebook))


def f(x, d=3):
    """Fixed decimals; negative numbers get a typographic minus sign."""
    return f"{float(x):.{d}f}".replace("-", "$-$")


def sf(x, d=3):
    """Signed: always shows + or minus."""
    return f"{float(x):+.{d}f}".replace("-", "$-$")


def pct(x, d=2):
    return f"\\SI{{{float(x):.{d}f}}}{{\\percent}}"


def num(n):
    return f"\\num{{{int(round(float(n)))}}}"


def nb_text(name):
    nb = json.load(open(NB / name))
    return "\n".join("".join(o.get("text", "")) for c in nb["cells"] if c["cell_type"] == "code"
                     for o in c.get("outputs", []))


def grab(text, pattern, what, group=1):
    m = re.search(pattern, text, re.M)
    assert m, f"pattern for {what} not found in notebook output"
    return m.group(group)


def write_table(name, colspec, header, rows, midrules=(), raw_header=None):
    head = raw_header if raw_header else " & ".join(header) + " \\\\"
    lines = [f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", head, "\\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            lines.append("\\midrule")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (GEN / f"tab_{name}.tex").write_text("\n".join(lines) + "\n")


def bold_best(values, fmt, higher=True):
    best = max(values) if higher else min(values)
    return [f"\\textbf{{{fmt(v)}}}" if np.isclose(v, best) else fmt(v) for v in values]


def latex_rule_items(s):
    s = s.replace("Mag=", "").replace("Hellenic-Cyprus Arc", "Hellenic--Cyprus arc")
    s = s.replace(">=20 km", "$\\geq$20\\,km").replace("10-20 km", "10--20\\,km").replace("5-10 km", "5--10\\,km")
    s = s.replace("Fixed 7.00 km", "fixed 7.00\\,km").replace("<5 km", "$<$5\\,km")
    s = s.replace("Central Anatolia / Other", "Central Anat./other")
    return s


# =================================================================================================================
# General
# =================================================================================================================
out04, out05, out06 = (nb_text(n) for n in ["04_association_mining.ipynb", "05_kmeans_clustering.ipynb",
                                            "06_hierarchical_dbscan_clustering.ipynb"])
years = re.findall(r"^(ML|MW/other|Md|Ml|Mw)\s+(\d{4})\s+(\d{4})\s+(\d+)$", out04, re.M)
assert len(years) == 5
M("NEvents", num(153439))
M("FirstYear", min(int(y[1]) for y in years), "04")
M("LastYear", max(int(y[2]) for y in years), "04")
abl = pd.read_csv(RES / "cls_feature_ablation_validation.csv").set_index("Scenario")
M("AtwoLightRecallAll", f(abl.iloc[0]["Val Light+ Recall"], 2))
M("AtwoLightRecallNoType", f(abl.loc["Without magnitude-scale type (type_*)", "Val Light+ Recall"], 2))
M("AtwoMacroFAll", f(abl.iloc[0]["Val Macro F1"]))
M("AtwoMacroFNoType", f(abl.loc["Without magnitude-scale type (type_*)", "Val Macro F1"]))

# =================================================================================================================
# II. Association rule mining (notebook 04)
# =================================================================================================================
single = pd.read_csv(RES / "assoc_single_item_lift_by_class.csv")
item_sup = single.groupby("item")["support"].sum()           # P(item) = sum over the three classes of P(item, class)
cls_sup = {}                                                  # P(class) = confidence / lift, identical for every item
for c in ["Micro", "Minor", "Light+"]:
    sc = single[single["class"] == c]
    base = sc["confidence"] / sc["lift"]
    assert np.allclose(base, base.iloc[0], atol=1e-6)
    cls_sup[c] = float(base.iloc[0])
M("SupMicro", f(cls_sup["Micro"])); M("SupMinor", f(cls_sup["Minor"])); M("SupLight", f(cls_sup["Light+"]))
M("SupLightPct", pct(100 * cls_sup["Light+"], 1)); M("SupMicroPct", pct(100 * cls_sup["Micro"], 1))
M("SupFixedDepth", pct(100 * item_sup["Depth=Fixed 7.00 km"], 1))
M("MaxLiftMicro", f(1 / cls_sup["Micro"], 2))
M("NItems", int(grab(out04, r"transactions x (\d+) items", "items")), "04")
lengths = dict(re.findall(r"^(\d)\s+(\d+)$", grab(out04, r"length\n((?:\d\s+\d+\n)+)", "itemset lengths"), re.M))
n_freq = int(grab(out04, r"found ([\d,]+) frequent itemsets", "itemsets").replace(",", ""))
assert sum(int(v) for v in lengths.values()) == n_freq
M("NFreqItemsets", num(n_freq), "04")
M("NRulesLift", num(grab(out04, r"Rules with lift > 1: ([\d,]+)", "rules").replace(",", "")), "04")
M("NRulesSingle", num(grab(out04, r"one consequent item: ([\d,]+) ->", "single").replace(",", "")), "04")
M("NRulesNonRed", num(grab(out04, r"-> ([\d,]+) after removing", "non-redundant").replace(",", "")), "04")
M("NFreqLow", num(grab(out04, r"max_len=4\): ([\d,]+) itemsets", "low itemsets").replace(",", "")), "04")
mag = pd.read_csv(RES / "assoc_rules_magnitude_minsup001.csv")
low = pd.read_csv(RES / "assoc_rules_lightplus_minsup0002.csv")
notype = pd.read_csv(RES / "assoc_rules_lightplus_without_type.csv")
cnt = mag["consequents"].value_counts()
M("NMagRulesMicro", cnt["Mag=Micro"]); M("NMagRulesMinor", cnt["Mag=Minor"]); M("NMagRulesLight", cnt["Mag=Light+"])
M("NMagRules", len(mag)); M("NLightRulesLow", len(low)); M("NLightRulesNoType", len(notype))
has_type = lambda s: "Type=" in s
M("ShareTypeMain", pct(100 * mag["antecedents"].apply(has_type).mean(), 1))
M("ShareTypeLow", pct(100 * low["antecedents"].apply(has_type).mean(), 1))
M("TopTenTypeLow", int(low.sort_values("lift", ascending=False).head(10)["antecedents"].apply(has_type).sum()))
best_nt = notype.sort_values("lift", ascending=False).iloc[0]
M("BestNoTypeLift", f(best_nt["lift"], 2)); M("MaxConfNoType", f(notype["confidence"].max(), 2)); M("BestNoTypeConf", f(best_nt["confidence"], 2))
lowmax = low.sort_values("lift", ascending=False).iloc[0]
M("BestLowLift", f(lowmax["lift"], 2)); M("BestLowConf", f(lowmax["confidence"], 2))
M("MaxConfLight", f(low["confidence"].max(), 2))
sv = single.set_index(["item", "class"])
conf = lambda item, c: sv.loc[(item, c), "confidence"]
liftv = lambda item, c: sv.loc[(item, c), "lift"]
M("PLightGivenMWother", f(conf("Type=MW/other", "Light+"), 2)); M("PLightGivenMw", f(conf("Type=Mw", "Light+"), 2))
M("PLightGivenMd", f(conf("Type=Md", "Light+"), 2)); M("PLightGivenML", f(conf("Type=ML", "Light+"), 2))
M("LiftMWotherLight", f(liftv("Type=MW/other", "Light+"), 2)); M("LiftMwLight", f(liftv("Type=Mw", "Light+"), 2))
M("SupMWotherLight", f(sv.loc[("Type=MW/other", "Light+"), "support"], 4))
M("PMicroGivenFixed", pct(100 * conf("Depth=Fixed 7.00 km", "Micro"), 1))
M("PMicroGivenTenTwenty", pct(100 * conf("Depth=10-20 km", "Micro"), 1))
M("PLightGivenFiveTen", f(conf("Depth=5-10 km", "Light+"), 3)); M("PLightGivenDeep", f(conf("Depth=>=20 km", "Light+"), 3))
M("LiftDeepMinor", f(liftv("Depth=>=20 km", "Minor"), 2)); M("LiftDeepMicro", f(liftv("Depth=>=20 km", "Micro"), 2)); M("LiftDeepLight", f(liftv("Depth=>=20 km", "Light+"), 2))
M("PMicroHellenic", f(conf("Zone=Hellenic-Cyprus Arc", "Micro"), 2))
other_zones = [z for z in item_sup.index if z.startswith("Zone=") and "Hellenic" not in z]
M("PMicroOtherMin", f(min(conf(z, "Micro") for z in other_zones), 2))
M("PMicroOtherMax", f(max(conf(z, "Micro") for z in other_zones), 2))
M("PMicroDay", f(np.mean([conf("TimeOfDay=Morning (06-12)", "Micro"), conf("TimeOfDay=Afternoon (12-18)", "Micro")]), 2))
M("PMicroNight", f(np.mean([conf("TimeOfDay=Evening (18-24)", "Micro"), conf("TimeOfDay=Night (00-06)", "Micro")]), 2))
yr = {t: (int(a), int(b)) for t, a, b, _ in years}
M("YearsMd", f"{yr['Md'][0]}--{yr['Md'][1]}", "04"); M("YearsMl", f"{yr['Ml'][0]}--{yr['Ml'][1]}", "04")
M("YearML", yr["ML"][0], "04"); M("YearMWother", yr["MW/other"][0], "04"); M("YearsMw", f"{yr['Mw'][0]}--{yr['Mw'][1]}", "04")
M("WinterLight", num(grab(out04, r"Light\+ events in winter: (\d+)", "winter")), "04")
M("WinterLightTwentyThree", num(grab(out04, r"of which in 2023: (\d+)", "2023")), "04")
M("LiftWinterAll", grab(out04, r"all years\s+: P\(Light\+\|Winter\) = [\d.]+, P\(Light\+\) = [\d.]+, lift = ([\d.]+)", "w"), "04")
M("LiftWinterNoTT", grab(out04, r"excluding 2023 : P\(Light\+\|Winter\) = [\d.]+, P\(Light\+\) = [\d.]+, lift = ([\d.]+)", "w"), "04")
M("LiftEafzAll", grab(out04, r"EAFZ all years : P\(Light\+\|EAFZ\) = [\d.]+, lift = ([\d.]+)", "e"), "04")
M("LiftEafzNoTT", grab(out04, r"EAFZ excluding 2023: P\(Light\+\|EAFZ\) = [\d.]+, lift = ([\d.]+)", "e"), "04")
M("VanRuleEvents", num(grab(out04, r"whole rule \{Season=Autumn, Type=Ml, Zone=East Anatolia\}: ([\d,]+)", "van").replace(",", "")), "04")
M("VanRuleTwentyEleven", num(grab(out04, r"of which in 2011: ([\d,]+)", "van").replace(",", "")), "04")
M("VanRuleTwentyElevenPct", pct(grab(out04, r"of which in 2011: [\d,]+ \(([\d.]+)%\)", "van"), 1), "04")
M("VanRuleVanPct", pct(grab(out04, r"of which in Van province: [\d,]+ \(([\d.]+)%\)", "van"), 1), "04")
M("LiftHellenicDeep", f(grab(out04, r"^\s+Depth=>=20 km Zone=Hellenic-Cyprus Arc\s+[\d.]+\s+[\d.]+\s+([\d.]+)", "hd"), 2), "04")
M("LiftAutumnMlEast", f(grab(out04, r"^\s+Season=Autumn, Type=Ml\s+Zone=East Anatolia\s+[\d.]+\s+[\d.]+\s+([\d.]+)", "am"), 2), "04")
zone_med = dict(re.findall(r"^(Aegean Graben|Hellenic-Cyprus Arc)\s+\d+\s+([\d.]+)", out04, re.M))
M("MedMagHellenic", f(zone_med["Hellenic-Cyprus Arc"], 1), "04"); M("MedMagAegean", f(zone_med["Aegean Graben"], 1), "04")

# Table: Apriori run summary
write_table("assoc_summary", "lr", ["Quantity", "Value"], [
    ["Transactions $\\times$ items", f"{num(153439)} $\\times$ {MACROS['NItems']}"],
    ["Run A: frequent itemsets", MACROS["NFreqItemsets"]],
    ["\\quad of length 1/2/3/4/5/6", "/".join(lengths[str(k)] for k in range(1, 7))],
    ["\\quad rules with lift $>1$", MACROS["NRulesLift"]],
    ["\\quad single consequent / non-redundant", f"{MACROS['NRulesSingle']} / {MACROS['NRulesNonRed']}"],
    ["\\quad $\\Rightarrow$ Micro / Minor / Light+", f"{MACROS['NMagRulesMicro']} / {MACROS['NMagRulesMinor']} / {MACROS['NMagRulesLight']}"],
    ["Run B: frequent itemsets", MACROS["NFreqLow"]],
    ["\\quad rules $\\Rightarrow$ Light+ (B / C)", f"{len(low)} / {len(notype)}"],
])

# Table: key rules with all five metrics
def rule_row(df, ante, cons, run):
    r = df[(df["antecedents"] == ante) & (df["consequents"] == cons)]
    assert len(r) == 1, (ante, cons)
    r = r.iloc[0]
    strip = lambda t: re.sub(r"(Type|Depth|Zone|Season)=", "", latex_rule_items(t))
    return [strip(ante), strip(cons), run, f(r["support"], 4),
            f(r["confidence"]), f(r["lift"], 2), f(r["leverage"], 4), f(r["conviction"], 2)]


rows = [
    rule_row(low, "Type=MW/other, Zone=Aegean Graben", "Mag=Light+", "B"),
    rule_row(low, "Type=MW/other", "Mag=Light+", "B"),
    rule_row(low, "Type=Mw", "Mag=Light+", "B"),
    rule_row(mag, "Type=Mw", "Mag=Minor", "A"),
    rule_row(mag, "Depth=Fixed 7.00 km, Type=Md", "Mag=Micro", "A"),
    rule_row(mag, "Depth=Fixed 7.00 km, Type=Md, Zone=Aegean Graben", "Mag=Micro", "A"),
    rule_row(notype, "Depth=>=20 km, Zone=Hellenic-Cyprus Arc", "Mag=Light+", "C"),
    rule_row(notype, "Depth=>=20 km", "Mag=Light+", "C"),
    rule_row(notype, "Zone=Hellenic-Cyprus Arc", "Mag=Light+", "C"),
    rule_row(mag, "Depth=>=20 km", "Mag=Minor", "A"),
    rule_row(mag, "Depth=10-20 km", "Mag=Light+", "A"),
    rule_row(mag, "Season=Winter", "Mag=Light+", "A"),
]
write_table("assoc_rules", "llcccccc",
            ["Antecedent $X$", "$Y$", "Run", "Supp.", "Conf.", "Lift", "Lev.", "Conv."], rows, midrules=(3, 6, 9))
r_mw_minor = mag[(mag.antecedents == "Type=Mw") & (mag.consequents == "Mag=Minor")].iloc[0]
M("LiftMwMinor", f(r_mw_minor["lift"], 2))
r_fx = mag[(mag.antecedents == "Depth=Fixed 7.00 km, Type=Md") & (mag.consequents == "Mag=Micro")].iloc[0]
M("ConfFixedMd", f(r_fx["confidence"], 2)); M("ConvFixedMd", f(r_fx["conviction"], 2))
micro_rules = mag[mag.consequents == "Mag=Micro"]
M("ConvMicroMin", f(micro_rules.sort_values("lift", ascending=False).head(5)["conviction"].min(), 1))
M("ConvMicroMax", f(micro_rules["conviction"].max(), 1))
M("LiftMicroTop", f(micro_rules["lift"].max(), 2))
r10 = mag[(mag.antecedents == "Depth=10-20 km") & (mag.consequents == "Mag=Light+")].iloc[0]
rw = mag[(mag.antecedents == "Season=Winter") & (mag.consequents == "Mag=Light+")].iloc[0]
M("LiftTenTwentyLight", f(r10["lift"], 2)); M("LiftWinterLight", f(rw["lift"], 2))
M("MaxLevLight", f(low["leverage"].max(), 4))

order_items = ["Depth=<5 km", "Depth=5-10 km", "Depth=Fixed 7.00 km", "Depth=10-20 km", "Depth=>=20 km",
               "Zone=NAFZ", "Zone=EAFZ", "Zone=East Anatolia", "Zone=Aegean Graben", "Zone=Hellenic-Cyprus Arc",
               "Zone=Central Anatolia / Other", "Season=Winter", "Season=Spring", "Season=Summer", "Season=Autumn",
               "TimeOfDay=Night (00-06)", "TimeOfDay=Morning (06-12)", "TimeOfDay=Afternoon (12-18)",
               "TimeOfDay=Evening (18-24)"]
assert set(order_items) <= set(item_sup.index)
rows = []
for it in order_items:
    label = latex_rule_items(it).replace("TimeOfDay=", "Time=").replace("Hellenic--Cyprus arc", "Hellenic--Cyprus")
    label = label.replace("(00-06)", "(00--06)").replace("(06-12)", "(06--12)").replace("(12-18)", "(12--18)").replace("(18-24)", "(18--24)")
    rows.append([label, f(item_sup[it], 3)] + [f(conf(it, c), 3) for c in ["Micro", "Minor", "Light+"]] + [f(liftv(it, "Light+"), 2)])
write_table("assoc_items", "lccccc", ["Item", "Supp.", "$P(\\text{Micro})$", "$P(\\text{Minor})$", "$P(\\text{L+})$", "Lift L+"], rows,
            midrules=(5, 11, 15))

# =================================================================================================================
# III. Clustering (notebooks 05 and 06)
# =================================================================================================================
ks = pd.read_csv(RES / "clust_kmeans_k_selection.csv").set_index("k")
kms = json.load(open(RES / "clust_kmeans_summary.json"))
prof = pd.read_csv(RES / "clust_kmeans_cluster_profiles.csv")
M("KmK", kms["k"]); M("KmSil", f(kms["silhouette_sampled_mean"])); M("KmDB", f(kms["davies_bouldin"]))
M("KmCH", num(kms["calinski_harabasz"]))
M("KmDropFourFive", num(ks.loc[5, "inertia_drop"] / 1e3) + "k"); M("KmDropFiveSix", num(ks.loc[6, "inertia_drop"] / 1e3) + "k")
M("KmSilFour", f(ks.loc[4, "silhouette_mean"])); M("KmSilDiff", f(ks.loc[4, "silhouette_mean"] - ks.loc[5, "silhouette_mean"])); M("KmSilFive", f(ks.loc[5, "silhouette_mean"]))
M("KmSilSdMax", f(ks["silhouette_sd"].max(), 4))
assert ks["davies_bouldin"].idxmin() == 5 and ks["silhouette_mean"].idxmax() == 4
M("KmDBFour", f(ks.loc[4, "davies_bouldin"]))
rows = [[str(k), num(r.inertia), "--" if pd.isna(r.inertia_drop) else num(r.inertia_drop),
         f(r.silhouette_mean), f(r.silhouette_sd, 4), f(r.davies_bouldin)] for k, r in ks.iterrows()]
bi = list(ks.index).index(5)
rows[bi] = [f"\\textbf{{{c}}}" for c in rows[bi]]
write_table("kmeans_ksel", "crrccc", ["$k$", "Inertia", "Drop", "Silhouette", "SD", "DB"], rows); M("KmDBSix", f(ks.loc[6, "davies_bouldin"]))
assert prof["size"].sum() == 153439
n5 = prof["n_M_ge_5"].sum()
M("KmNMfive", num(n5)); M("KmCThreeMfive", num(prof.loc[3, "n_M_ge_5"]))
M("KmCThreeMfivePct", pct(100 * prof.loc[3, "n_M_ge_5"] / n5, 1))
for c, w in enumerate(["Zero", "One", "Two", "Three", "Four"]):
    M(f"KmC{w}Pct", pct(prof.loc[c, "pct_of_catalog"], 1)); M(f"KmC{w}Mag", f(prof.loc[c, "centroid_magnitude"], 2))
    M(f"KmC{w}Depth", f(prof.loc[c, "centroid_depth"], 1)); M(f"KmC{w}Light", pct(prof.loc[c, "pct_light_plus"], 1))
M("KmCFourMedDepth", f(prof.loc[4, "median_depth"], 1))
rows = []
for _, r in prof.iterrows():
    provs = ", ".join(p.split(" (")[0] for p in r["top_provinces"].split("), ")[:2])
    rows.append([f"C{int(r.cluster)}", num(r["size"]), f(r.pct_of_catalog, 1), f(r.centroid_latitude, 2),
                 f(r.centroid_longitude, 2), f(r.centroid_depth, 1), f(r.centroid_magnitude, 2),
                 num(r.n_M_ge_5), f(r.pct_light_plus, 1), provs.replace("Offshore / Sea", "offshore")])
write_table("kmeans_profiles", "lrrrrrrrrl",
            ["", "Size", "\\%", "Lat.", "Lon.", "Depth", "$M$", "$M{\\geq}5$", "L+ \\%", "Top provinces"], rows)
comp = pd.read_csv(RES / "clust_kmeans_cluster_vs_zone_pct_of_cluster.csv", index_col=0)
rec = pd.read_csv(RES / "clust_kmeans_cluster_vs_zone_pct_of_zone.csv", index_col=0)
k6 = pd.read_csv(RES / "clust_kmeans_k6_sensitivity.csv", index_col=0)
loc = pd.read_csv(RES / "clust_kmeans_location_only.csv", index_col=0)
M("AegInCZero", pct(comp.loc[0, "Aegean Graben"], 1)); M("AegInCTwo", pct(comp.loc[2, "Aegean Graben"], 1))
M("EafzToCOne", pct(rec.loc[1, "EAFZ"], 1)); M("COneEastAnat", pct(comp.loc[1, "East Anatolia"], 1))
M("COneEafz", pct(comp.loc[1, "EAFZ"], 1)); M("KsixEafz", pct(k6["EAFZ"].max(), 1))
M("NafzToCZero", pct(rec.loc[0, "NAFZ"], 1)); M("NafzToCOne", pct(rec.loc[1, "NAFZ"], 1))
M("LocBestNafz", pct(loc["NAFZ"].max(), 1)); M("CFourHellenic", pct(comp.loc[4, "Hellenic-Cyprus Arc"], 1))
loc_rec = grab(out05, r"Location-only: where each zone's events went.*?\n(?:.*\n){2}((?:\d .*\n){5})", "loc recall")
nafz_loc = sorted([float(l.split()[1]) for l in loc_rec.strip().splitlines()], reverse=True)
M("LocNafzSplit", ", ".join(pct(v, 1) for v in nafz_loc if v > 0), "05")
M("LocNafzN", sum(v > 0 for v in nafz_loc), "05")

# Hierarchical
hs = json.load(open(RES / "clust_hier_dbscan_summary.json"))
hm = pd.read_csv(RES / "clust_hier_metrics_by_k.csv")
hp = pd.read_csv(RES / "clust_hier_cluster_profiles.csv")
khs = pd.read_csv(RES / "clust_kmeans_vs_hierarchical_sample.csv")
H = hs["hierarchical"]
M("HierN", num(H["sample_size"])); M("HierGB", f(H["full_condensed_gb"], 2)); M("HierGBFull", f(H["full_matrix_gb"], 2))
M("HierMB", grab(out06, r"\(([\d.]+) MB\)", "MB"), "06")
M("HierPairsFull", num(grab(out06, r"C\(N,2\) = ([\d,]+) pairs", "pairs").replace(",", "")), "06")
shares = dict(re.findall(r"^\s+(Micro|Minor|Light\+) \S+\s*: Full =\s+[\d.]+% \| Sample =\s+([\d.]+)%", out06, re.M))
M("HierMicroPct", pct(shares["Micro"])); M("HierMinorPct", pct(shares["Minor"])); M("HierLightPct", pct(shares["Light+"]))
FROM_NOTEBOOK += [("HierMicroPct", "06"), ("HierMinorPct", "06"), ("HierLightPct", "06")]
M("CophSingle", f(H["cophenetic_single"])); M("CophComplete", f(H["cophenetic_complete"]))
M("CutSingle", grab(out06, r"Single linkage dendrogram cut height for k=3: ([\d.]+)", "cut"), "06")
M("CutComplete", grab(out06, r"Complete linkage dendrogram cut height for k=3: ([\d.]+)", "cut"), "06")
cs = hm[hm.linkage == "Complete"].set_index("k"); ss = hm[hm.linkage == "Single"].set_index("k")
M("SilCompleteTwo", f(cs.loc[2, "silhouette"])); M("CompleteTwoLargest", pct(cs.loc[2, "max_cluster_pct"]))
M("CHCompleteMax", f(cs["calinski_harabasz"].max(), 2)); M("CHCompleteMaxK", int(cs["calinski_harabasz"].idxmax()))
M("SingleLargestMin", pct(ss["max_cluster_pct"].min())); M("SingleLargestMax", pct(ss["max_cluster_pct"].max()))
M("SingleSingletonsMax", int(ss["n_singletons"].max()))
M("CompleteLargestMin", pct(cs.loc[[2, 3, 4, 5, 6], "max_cluster_pct"].min()))
M("CHRatio", f(cs.loc[3, "calinski_harabasz"] / ss.loc[3, "calinski_harabasz"], 1))
cp = hp[hp.linkage == "Complete"].sort_values("count", ascending=False).reset_index(drop=True)
sp = hp[hp.linkage == "Single"].sort_values("count", ascending=False).reset_index(drop=True)
M("CompleteBig", num(cp.loc[0, "count"])); M("CompleteBigPct", pct(cp.loc[0, "pct_of_sample"]))
M("CompleteRmsN", num(cp.loc[1, "count"])); M("CompleteRmsMean", f(cp.loc[1, "mean_rms"], 1))
M("CompleteBigRms", f(cp.loc[0, "mean_rms"], 2))
M("CompleteDeepN", num(cp.loc[2, "count"])); M("CompleteDeepDepth", f(cp.loc[2, "mean_depth"], 1))
M("SingleBig", num(sp.loc[0, "count"])); M("SingleBigPct", pct(sp.loc[0, "pct_of_sample"]))
deep = sp[sp["count"] == 1].sort_values("mean_depth", ascending=False)
M("SingleOutDeep", f(deep.iloc[0]["mean_depth"], 1)); M("SingleOutTwoDepth", f(deep.iloc[1]["mean_depth"], 1))
M("SingleOutTwoMag", f(deep.iloc[1]["mean_mag"], 1))
rows = []
for k in (3, 5):
    sub = khs[khs.k == k].set_index("method")
    for meth, coph in [("Single linkage", MACROS["CophSingle"]), ("Complete linkage", MACROS["CophComplete"]), ("K-Means", "--")]:
        r = sub.loc[meth]
        rows.append([str(k), meth, coph, f(r.silhouette), f(r.davies_bouldin), f(r.calinski_harabasz, 1),
                     f(r.max_cluster_pct, 2), str(int(r.min_cluster_size)), str(int(r.n_singletons))])
write_table("hier_metrics", "clccccccc",
            ["$k$", "Method", "$r_c$", "Sil.\\,$\\uparrow$", "DB\\,$\\downarrow$", "CH\\,$\\uparrow$",
             "Largest \\%", "Min.", "Singl."], rows, midrules=(3,))
k3 = khs[khs.k == 3].set_index("method")
M("KmSampleCH", f(k3.loc["K-Means", "calinski_harabasz"], 0)); M("KmSampleSil", f(k3.loc["K-Means", "silhouette"]))
M("KmSampleLargest", pct(k3.loc["K-Means", "max_cluster_pct"], 1))
M("SilSingleThree", f(k3.loc["Single linkage", "silhouette"])); M("SilCompleteThree", f(k3.loc["Complete linkage", "silhouette"]))
M("CHSingleThree", f(k3.loc["Single linkage", "calinski_harabasz"], 1))
M("CHCompleteThree", f(k3.loc["Complete linkage", "calinski_harabasz"], 1))

# DBSCAN
D = hs["dbscan"]
sens = pd.read_csv(RES / "clust_dbscan_sensitivity.csv")
dbs = pd.read_csv(RES / "clust_dbscan_cluster_summary.csv")
M("DbClusters", D["n_clusters"]); M("DbNoise", num(D["noise_count"])); M("DbNoisePct", pct(D["noise_pct"]))
M("DbClustered", num(D["clustered_count"])); M("DbClusteredPct", pct(D["clustered_pct"]))
M("DbElbowPct", f(D["k100_elbow_pct_at_12km"], 1))
kd = dict(re.findall(r"P([\d.]+)=([\d.]+)", grab(out06, r"k=100: (.*)", "kdist")))
M("KdistFifty", f(kd["50.0"], 2), "06"); M("KdistSeventyFive", f(kd["75.0"], 2), "06"); M("KdistNinetyFive", f(kd["95.0"], 2), "06")
M("KdistNineNineFive", f(kd["99.5"], 2), "06")
M("KneeHundred", grab(out06, r"Knee for k=100 \| P95 cap: ([\d.]+) km", "knee"), "06")
s100 = sens[sens.min_samples == 100].set_index("eps_km")
M("SweepClustersTwelve", int(s100.loc[12.0, "n_clusters"])); M("SweepClustersFifteen", int(s100.loc[15.0, "n_clusters"]))
M("SweepLargestTwelve", pct(s100.loc[12.0, "largest_cluster_pct"], 1)); M("SweepLargestFifteen", pct(s100.loc[15.0, "largest_cluster_pct"], 1))
M("SweepSilTwelve", f(s100.loc[12.0, "haversine_silhouette_8k"])); M("SweepSilFifteen", f(s100.loc[15.0, "haversine_silhouette_8k"]))
M("SweepNoiseFour", pct(s100.loc[4.0, "noise_pct"], 1)); M("SweepNoiseTwentyFive", pct(s100.loc[25.0, "noise_pct"], 1))
M("SweepLargestTwentyFiveFifty", pct(sens[(sens.min_samples == 50) & (sens.eps_km == 25.0)].iloc[0]["largest_cluster_pct"], 1))
M("DbTopFivePct", pct(s100.loc[12.0, "top5_clusters_pct"]))
noise = dbs[dbs.cluster_id == -1].iloc[0]
cl = dbs[dbs.cluster_id != -1].reset_index(drop=True)
M("DbNoiseDepth", f(noise.mean_depth, 2)); M("DbNoiseLight", pct(noise.light_plus_pct))
top10 = cl.head(10)
M("DbTopDepthMin", f(top10.mean_depth.min(), 1)); M("DbTopDepthMax", f(top10.mean_depth.max(), 1))
rows = [["Noise", "--", num(noise["count"]), f(noise.pct_of_catalog, 2), f(noise.mean_depth, 1),
         f(noise.mean_mag, 2), f(noise.max_mag, 1), f(noise.light_plus_pct, 2)]]
for _, r in top10.iterrows():
    rows.append([f"C{int(r.cluster_id)}", r.dominant_province, num(r["count"]), f(r.pct_of_catalog, 2),
                 f(r.mean_depth, 1), f(r.mean_mag, 2), f(r.max_mag, 1), f(r.light_plus_pct, 2)])
write_table("dbscan_clusters", "llrrrrrr", ["", "Province", "Events", "\\%", "Depth", "$\\bar M$", "$M_{\\max}$", "L+ \\%"],
            rows, midrules=(1,))
for cid, name in [(0, "Kahra"), (4, "Izmir"), (5, "Duzce"), (11, "Bingol"), (3, "Van"), (9, "Tekirdag")]:
    r = cl[cl.cluster_id == cid].iloc[0]
    M(f"Db{name}N", num(r["count"])); M(f"Db{name}Max", f(r.max_mag, 1)); M(f"Db{name}Light", pct(r.light_plus_pct, 1))
rows = []
for _, r in sens.sort_values(["min_samples", "eps_km"]).iterrows():
    rows.append([str(int(r.min_samples)), f(r.eps_km, 0), str(int(r.n_clusters)), f(r.noise_pct, 2),
                 f(r.largest_cluster_pct, 2), f(r.top5_clusters_pct, 2), f(r.haversine_silhouette_8k)])
write_table("dbscan_sweep", "ccrrrrr", ["$m$", "$\\varepsilon$ (km)", "Clust.", "Noise \\%",
                                       "Largest \\%", "Top-5 \\%", "Sil."], rows, midrules=(8,))
# Comparison
kd_vs = pd.read_csv(RES / "clust_kmeans_vs_dbscan.csv")
M("AriKm", f(kms["ARI_kmeans4f_vs_dbscan"])); M("NmiKm", f(kms["NMI_kmeans4f_vs_dbscan"]))
M("AriLoc", f(kms["ARI_kmeansLoc_vs_dbscan"])); M("NmiLoc", f(kms["NMI_kmeansLoc_vs_dbscan"]))
M("DbPerKmMin", int(kd_vs.n_dbscan_clusters.min())); M("DbPerKmMax", int(kd_vs.n_dbscan_clusters.max()))
M("CFourNoise", pct(kd_vs.loc[4, "pct_dbscan_noise"], 1))
M("OtherNoiseMin", pct(kd_vs.loc[:3, "pct_dbscan_noise"].min(), 1)); M("OtherNoiseMax", pct(kd_vs.loc[:3, "pct_dbscan_noise"].max(), 1))
t5 = pd.read_csv(RES / "clust_kmeans_dbscan_top5_mapping.csv")
share = t5["main_kmeans_cluster"].str.extract(r"\(([\d.]+)%\)")[0].astype(float)
loc_share = t5["main_kmeans_loc_cluster"].str.extract(r"\(([\d.]+)%\)")[0].astype(float)
M("TopFiveKmMin", pct(share.min(), 1)); M("TopFiveKmMax", pct(share.max(), 1))
M("TopFiveLocMin", pct(loc_share.min(), 1)); M("TopFiveLocMax", pct(loc_share.max(), 1))
largest_db = 100 * cl["count"].max() / 153439
write_table("cluster_comparison", "lcccc", ["", "K-Means", "Single", "Compl.", "DBSCAN"], [
    ["Data", "all events", "$n={}$".format(num(4000)), "$n={}$".format(num(4000)), "all events"],
    ["Features", "4", "5", "5", "2 (lat/lon)"],
    ["Distance", "Euclidean", "Euclidean", "Euclidean", "Haversine"],
    ["Clusters", str(kms["k"]), "3", "3", str(D["n_clusters"])],
    ["Largest cluster \\%", f(prof.pct_of_catalog.max(), 1), f(ss.loc[3, "max_cluster_pct"], 2),
     f(cs.loc[3, "max_cluster_pct"], 2), f(largest_db, 1)],
    ["Noise \\%", "--", "--", "--", f(D["noise_pct"], 2)],
    ["Silhouette", f(kms["silhouette_sampled_mean"]), f(ss.loc[3, "silhouette"]), f(cs.loc[3, "silhouette"]),
     f(s100.loc[12.0, "haversine_silhouette_8k"])],
])
M("DbLargestPct", pct(largest_db, 1))

# =================================================================================================================
# IV. Ensemble learning (notebook 07)
# =================================================================================================================
tm = pd.read_csv(RES / "ens_test_metrics.csv").set_index("Model")
order = ["Majority baseline", "Decision Tree", "AdaBoost", "Random Forest"]
tm = tm.loc[order]
assert np.allclose(tm["Recall (Weighted)"], tm["Accuracy"])     # weighted recall is the accuracy: not repeated
cols = [("Accuracy", "Acc."), ("F1-Score (Weighted)", "F1$_w$"), ("Precision (Macro)", "P$_m$"), ("Recall (Macro)", "R$_m$"),
        ("F1-Score (Macro)", "F1$_m$"), ("Light+ Recall", "R$_{L+}$"), ("ROC-AUC (OvR, Macro)", "AUC"),
        ("PR-AUC (Light+)", "PR$_{L+}$")]
body = {c: bold_best(tm[c].values, lambda v: f(v)) for c, _ in cols}
body["t1"] = [f(v, 2) for v in tm["Train seconds (1 core)"]]
body["tall"] = [f(v, 1) if m == "Random Forest" else "--" for m, v in zip(order, tm["Train seconds (all cores)"])]
body["t1"] = [f(v, 1) if m != "Majority baseline" else "$<$0.1" for m, v in zip(order, tm["Train seconds (1 core)"])]
short = {"Majority baseline": "Baseline", "Decision Tree": "DT", "AdaBoost": "AdaBoost", "Random Forest": "RF"}
rows = [[short[m]] + [body[c][i] for c, _ in cols] + [body["t1"][i], body["tall"][i]] for i, m in enumerate(order)]
write_table("ens_test", "l" + "c" * 12, ["Model"] + [h for _, h in cols] + ["$t_1$ (s)", "$t_{\\mathrm{all}}$ (s)"], rows)
key = {"Decision Tree": "DT", "AdaBoost": "Ada", "Random Forest": "RF", "Majority baseline": "Base"}
for m, k in key.items():
    M(f"{k}Acc", f(tm.loc[m, "Accuracy"])); M(f"{k}MacroF", f(tm.loc[m, "F1-Score (Macro)"]))
    M(f"{k}WF", f(tm.loc[m, "F1-Score (Weighted)"])); M(f"{k}LightRec", f(tm.loc[m, "Light+ Recall"]))
    M(f"{k}LightPrec", f(tm.loc[m, "Light+ Precision"])); M(f"{k}AUC", f(tm.loc[m, "ROC-AUC (OvR, Macro)"]))
    M(f"{k}PRAUC", f(tm.loc[m, "PR-AUC (Light+)"])); M(f"{k}MinorRec", f(tm.loc[m, "Minor Recall"]))
    M(f"{k}TrainOne", f(tm.loc[m, "Train seconds (1 core)"], 1 if m != "Decision Tree" else 2))
    M(f"{k}TrainAll", f(tm.loc[m, "Train seconds (all cores)"], 1 if m != "Decision Tree" else 2))
tim = pd.read_csv(RES / "ens_timing.csv").set_index("Model")
M("RFLeaves", num(tim.loc["Random Forest", "Total leaves"])); M("AdaLeaves", num(tim.loc["AdaBoost", "Total leaves"]))
M("RFSpeedup", f(tim.loc["Random Forest", "Train seconds (1 core)"] / tim.loc["Random Forest", "Train seconds (all cores)"], 1))
summ = json.load(open(RES / "ens_xai_summary.json"))
E = summ["ensemble"]
sel = E["selected_hyperparameters"]
M("AdaDepth", sel["adaboost"]["max_depth"]); M("AdaLR", sel["adaboost"]["learning_rate"]); M("AdaRounds", sel["adaboost"]["n_estimators"])
M("RFDepth", sel["random_forest"]["max_depth"]); M("RFLeaf", sel["random_forest"]["min_samples_leaf"])
M("RFMaxFeat", sel["random_forest"]["max_features"]); M("RFTrees", sel["random_forest"]["n_estimators"])
M("DTDepth", sel["decision_tree"]["max_depth"]); M("DTLeaf", sel["decision_tree"]["min_samples_leaf"])
gap = pd.read_csv(RES / "ens_train_val_gap.csv").set_index("Model")
for m, k in [("Decision Tree", "DT"), ("AdaBoost", "Ada"), ("Random Forest", "RF")]:
    M(f"{k}ValMacroF", f(gap.loc[m, "Val Macro F1"])); M(f"{k}TrainMacroF", f(gap.loc[m, "Train Macro F1"]))
    M(f"{k}Gap", f(gap.loc[m, "Macro F1 gap (train - val)"]))
M("RFOOB", f(gap.loc["Random Forest", "OOB Accuracy"])); M("RFTrainAcc", f(gap.loc["Random Forest", "Train Accuracy"], 2))
ag = pd.read_csv(RES / "ens_validation_grid_adaboost.csv")
best_by_depth = ag.loc[ag.groupby("max_depth")["val_macro_f1"].idxmax()]
rows = [[str(int(r.max_depth)), f(r.learning_rate, 1), str(int(r.best_n_estimators)), f(r.val_macro_f1),
         f(r.val_accuracy), f(r.train_macro_f1_at_best), f(r.fit_seconds_400_rounds, 0)] for _, r in best_by_depth.iterrows()]
rows = [[c if i else c for i, c in enumerate(r)] for r in rows]
bi = int(np.argmax(best_by_depth.val_macro_f1.values))
rows[bi][3] = f"\\textbf{{{rows[bi][3]}}}"
write_table("ada_grid", "ccccccc", ["Depth", "$\\eta$", "Rounds", "Val.\\ F1$_m$", "Val.\\ acc.", "Train F1$_m$", "Fit (s)"], rows)
M("AdaStumpBest", f(ag[ag.max_depth == 1].val_macro_f1.max()))
M("AdaDepthTenBest", f(ag[ag.max_depth == 10].val_macro_f1.max())); M("AdaDepthTwelveBest", f(ag[ag.max_depth == 12].val_macro_f1.max()))
M("AdaDepthSixBest", f(ag[ag.max_depth == 6].val_macro_f1.max()))
M("AdaTrainTwelve", f(ag[(ag.max_depth == 12) & (ag.learning_rate == 1.0)].iloc[0].train_macro_f1_at_best))
M("AdaNConfigs", len(ag))
st = pd.read_csv(RES / "ens_adaboost_staged_curves.csv")
sc = st[(st.max_depth == sel["adaboost"]["max_depth"]) & (st.learning_rate == sel["adaboost"]["learning_rate"])].set_index("n_estimators")
M("AdaTrainAtSel", f(sc.loc[sel["adaboost"]["n_estimators"], "train_macro_f1"]))
M("AdaTrainFourHundred", f(sc.loc[400, "train_macro_f1"])); M("AdaValFourHundred", f(sc.loc[400, "val_macro_f1"]))
rg = pd.read_csv(RES / "ens_validation_grid_rf.csv")
M("RFNConfigs", len(rg))
rows = []
for _, r in rg.sort_values("val_macro_f1", ascending=False).head(6).iterrows():
    rows.append(["none" if pd.isna(r.max_depth) else str(int(r.max_depth)), str(int(r.min_samples_leaf)),
                 str(r.max_features).replace("sqrt", "$\\sqrt{p}$"), f(r.val_macro_f1), f(r.val_accuracy),
                 f(r.val_lightplus_recall), f(r.oob_accuracy)])
rows[0][3] = f"\\textbf{{{rows[0][3]}}}"
write_table("rf_grid", "ccccccc", ["Depth", "Leaf", "Features", "Val.\\ F1$_m$", "Val.\\ acc.", "Val.\\ R$_{L+}$", "OOB acc."], rows)
M("RFUnlimitedVal", f(rg[rg.max_depth.isna() & (rg.min_samples_leaf == 1) & (rg.max_features.astype(str) == "0.5")].iloc[0].val_macro_f1))
tc = pd.read_csv(RES / "ens_rf_trees_curve.csv").set_index("n_trees")
M("RFOneTree", f(tc.loc[1, "val_macro_f1"])); M("RFTwentyFive", f(tc.loc[25, "val_macro_f1"]))
M("RFCurveMin", f(tc.loc[25:, "val_macro_f1"].min())); M("RFCurveMax", f(tc.loc[25:, "val_macro_f1"].max()))
bs = pd.read_csv(RES / "ens_bootstrap_ci_test.csv")
bs = bs[bs.Comparison.str.contains(" - ")]
rows = []
for comp_name in ["AdaBoost - Random Forest", "AdaBoost - Decision Tree", "Random Forest - Decision Tree"]:
    for i, (_, r) in enumerate(bs[bs.Comparison == comp_name].iterrows()):
        sig = "" if (r["CI 2.5%"] <= 0 <= r["CI 97.5%"]) else "$^{*}$"
        rows.append([comp_name.replace(" - ", " -- ").replace("Random Forest", "RF").replace("Decision Tree", "DT") if i == 0 else "",
                     r.Metric.replace("Light+", "Light+"), sf(r['Point estimate']) + sig,
                     f"[{sf(r['CI 2.5%'])}, {sf(r['CI 97.5%'])}]"])
write_table("bootstrap", "llcc", ["Comparison", "Metric", "Diff.", "95\\% CI"], rows, midrules=(4, 8))
B = bs.set_index(["Comparison", "Metric"])
for (c, mtr), k in [(("AdaBoost - Random Forest", "Accuracy"), "BsAccAR"), (("AdaBoost - Random Forest", "Macro F1"), "BsMacroAR"),
                    (("AdaBoost - Random Forest", "Light+ Recall"), "BsLightAR"), (("AdaBoost - Random Forest", "Light+ F1"), "BsLightFAR"),
                    (("AdaBoost - Decision Tree", "Macro F1"), "BsMacroAD"), (("Random Forest - Decision Tree", "Macro F1"), "BsMacroRD"),
                    (("Random Forest - Decision Tree", "Light+ Recall"), "BsLightRD")]:
    r = B.loc[(c, mtr)]
    M(k, sf(r["Point estimate"])); M(k + "Lo", sf(r["CI 2.5%"])); M(k + "Hi", sf(r["CI 97.5%"]))
pdg = pd.read_csv(RES / "ens_probability_diagnostics.csv").set_index("Model")
rows = []
pcols = [("Brier score (multi-class)", "Brier\\,$\\downarrow$", False), ("Log loss", "LL\\,$\\downarrow$", False),
         ("Max probability: median", "$\\tilde{p}_{\\max}$", None), ("ROC-AUC Micro vs. rest", "Micro", True),
         ("ROC-AUC Minor vs. rest", "Minor", True), ("ROC-AUC Light+ vs. rest", "L+", True)]
cells = {}
for c, _, hi in pcols:
    vals = pdg.loc[["Decision Tree", "AdaBoost", "Random Forest"], c].values
    cells[c] = bold_best(vals, lambda v: f(v), hi) if hi is not None else [f(v) for v in vals]
for i, m in enumerate(["DT", "AdaBoost", "RF"]):
    rows.append([m] + [cells[c][i] for c, _, _ in pcols])
write_table("proba", "lcccccc", None, rows, raw_header=" & & & & \\multicolumn{3}{c}{ROC-AUC, one vs.\\ rest} \\\\\n"
            "\\cmidrule(lr){5-7}\n" + " & ".join(["Model"] + [h for _, h, _ in pcols]) + " \\\\")
for m, k in [("Decision Tree", "DT"), ("AdaBoost", "Ada"), ("Random Forest", "RF")]:
    M(f"{k}Brier", f(pdg.loc[m, "Brier score (multi-class)"])); M(f"{k}PmaxMed", f(pdg.loc[m, "Max probability: median"]))
    M(f"{k}AUCMinor", f(pdg.loc[m, "ROC-AUC Minor vs. rest"])); M(f"{k}AUCLight", f(pdg.loc[m, "ROC-AUC Light+ vs. rest"]))
    M(f"{k}AUCMicro", f(pdg.loc[m, "ROC-AUC Micro vs. rest"]))
M("AdaPmaxNinetyFive", f(pdg.loc["AdaBoost", "Max probability: 95th pct"]))
cb = pd.read_csv(RES / "ens_class_balance.csv")
rows = [[r.Model.replace("Random Forest", "RF"), r.Variant, r.Split, f(r.Accuracy), f(r["Macro F1"]), f(r["Light+ Precision"]),
         f(r["Light+ Recall"]), str(int(r["Light+ predicted"]))] for _, r in cb.iterrows()]
write_table("class_balance", "lllccccr", ["Model", "Variant", "Split", "Acc.", "F1$_m$", "P$_{L+}$", "R$_{L+}$", "\\#L+"], rows, midrules=(4,))
cbt = cb[cb.Split == "Test"].set_index(["Model", "Variant"])
M("AdaBalLightRec", f(cbt.loc[("AdaBoost", "Balanced"), "Light+ Recall"])); M("AdaBalLightPrec", f(cbt.loc[("AdaBoost", "Balanced"), "Light+ Precision"]))
M("AdaBalMacroF", f(cbt.loc[("AdaBoost", "Balanced"), "Macro F1"])); M("AdaBalAcc", f(cbt.loc[("AdaBoost", "Balanced"), "Accuracy"]))
M("RFBalLightRec", f(cbt.loc[("Random Forest", "Balanced"), "Light+ Recall"])); M("RFBalMacroF", f(cbt.loc[("Random Forest", "Balanced"), "Macro F1"]))
be = pd.read_csv(RES / "ens_boundary_error.csv")
rows = [[str(r["Distance bin"]), num(r["Test events"]), f(100 * r["Share of test set"], 1), f(r["Decision Tree error rate"]),
         f(r["AdaBoost error rate"]), f(r["Random Forest error rate"]), sf(r['AdaBoost - RF error rate'])] for _, r in be.iterrows()]
rows = [[c.replace("≥", "$\\geq$") for c in r] for r in rows]
write_table("boundary", "crrcccc", ["Bin", "Events", "\\%", "DT", "Ada", "RF", "Ada$-$RF"], rows)
M("BoundaryErrZero", f(be.iloc[0]["AdaBoost error rate"], 2))
M("BoundaryZeroShare", pct(100 * be.iloc[0]["Share of test set"], 1))
M("BoundaryFarContribPct", pct(100 * be.iloc[-1]["Contribution to overall AdaBoost - RF error"] / be["Contribution to overall AdaBoost - RF error"].sum(), 0))
M("BoundaryFarErrAda", f(be.iloc[-1]["AdaBoost error rate"], 3)); M("BoundaryFarErrRF", f(be.iloc[-1]["Random Forest error rate"], 3))
M("BoundaryZeroErrRF", f(be.iloc[0]["Random Forest error rate"], 3))
sp = E["split"]
M("NTrain", num(sp["train"])); M("NVal", num(sp["validation"])); M("NTest", num(sp["test"])); M("NFeat", len(sp["features"]))
out07 = nb_text("07_ensemble_learning.ipynb")
tc_counts = [int(x) for x in grab(out07, r"Testing\s+: [\d,]+ rows \| class counts \[([\d, ]+)\]", "test counts").split(",")]
assert sum(tc_counts) == sp["test"]
M("NTestLight", num(tc_counts[2]), "07")
M("BoundaryGapZero", sf(be.iloc[0]['AdaBoost - RF error rate'])); M("BoundaryGapFar", sf(be.iloc[-1]['AdaBoost - RF error rate']))
wb = pd.read_csv(RES / "ens_adaboost_weight_by_boundary.csv")
M("WeightRatioZero", f(wb.iloc[0]["Weight / sample ratio"], 2)); M("WeightShareZero", pct(100 * wb.iloc[0]["Share of AdaBoost weight (last round)"], 1))
M("SampleShareZero", pct(100 * wb.iloc[0]["Share of training samples"], 1))

# =================================================================================================================
# V. Interpretable AI (notebook 08)
# =================================================================================================================
X = summ["xai"]
M("XaiRmseMag", f(X["regression_reproduction_test_rmse"]["magnitude"], 4)); M("XaiRmseDepth", f(X["regression_reproduction_test_rmse"]["depth"], 4))
M("XaiSub", num(X["regression_subsample_size"]))
pm = X["regression_top5_permutation_rmse_increase"]
M("PermYearMag", f(pm["magnitude"]["year"], 4)); M("PermOtherMag", f(pm["magnitude"]["type_Other"], 4)); M("PermMwMag", f(pm["magnitude"]["type_Mw"], 4))
M("PermLatDepth", f(pm["depth"]["latitude"], 3)); M("PermLonDepth", f(pm["depth"]["longitude"], 3)); M("PermMagDepth", f(pm["depth"]["magnitude"], 3))
rp = pd.read_csv(RES / "xai_reg_permutation_importance.csv")
M("PermYearMagPct", pct(rp[(rp.Target == "magnitude") & (rp.Feature == "year")].iloc[0]["Relative to subsample RMSE (%)"], 1))
ch = X["pdp_change_grid_end_minus_start"]
M("PdpYearChange", f(ch["magnitude"]["year"], 3)); M("PdpDepthChangeMag", sf(ch["magnitude"]["depth"]))
M("PdpMagChangeDepth", sf(ch["depth"]["magnitude"], 2)); M("PdpLatChangeDepth", f(ch["depth"]["latitude"], 2))
M("PdpRmsChangeMag", sf(ch["magnitude"]["rms"]))
pv = pd.read_csv(RES / "xai_pdp_values.csv")
g = pv[(pv.Target == "magnitude") & (pv.Method == "PDP") & (pv.Feature == "year")]["Grid value"]
M("PdpYearFrom", int(g.min())); M("PdpYearTo", int(g.max()))
g = pv[(pv.Target == "depth") & (pv.Method == "PDP") & (pv.Feature == "magnitude")]["Grid value"]
M("PdpMagFrom", f(g.min(), 1)); M("PdpMagTo", f(g.max(), 1))
g = pv[(pv.Target == "magnitude") & (pv.Method == "PDP") & (pv.Feature == "depth")]["Grid value"]
M("PdpDepthFrom", f(g.min(), 1)); M("PdpDepthTo", f(g.max(), 1))
ts = X["type_pdp_shift"]
M("TypeOtherMag", sf(ts["magnitude"]["Other"])); M("TypeMwMag", sf(ts["magnitude"]["Mw"]))
M("TypeMdMag", sf(ts["magnitude"]["Md"])); M("TypeMlMag", sf(ts["magnitude"]["Ml"]))
M("TypeDepthMin", sf(min(ts["depth"].values()), 2)); M("TypeDepthMax", sf(max(ts["depth"].values()), 2))
av = X["ale_vs_pdp"]
M("AleYearDiff", f(av["magnitude"]["year"]["max_abs_diff"], 3)); M("AleYearRange", f(av["magnitude"]["year"]["ale_range"], 3))
M("PdpYearRange", f(av["magnitude"]["year"]["pdp_range"], 3))
M("AleOtherMagMax", f(max(v["max_abs_diff"] for k, v in av["magnitude"].items() if k != "year"), 3))
M("AleLatDiff", f(av["depth"]["latitude"]["max_abs_diff"], 2)); M("AleMagDepthDiff", f(av["depth"]["magnitude"]["max_abs_diff"], 2))
M("AleRmsDepthDiff", f(av["depth"]["rms"]["max_abs_diff"], 2))
pv2 = pv[(pv.Method == "PDP 2D")] if "PDP 2D" in set(pv.Method) else pv[pv["Grid value 2"].notna()]
for tgt, k in [("magnitude", "Mag"), ("depth", "Depth")]:
    sub = pv2[pv2.Target == tgt]
    M(f"PdpTwoD{k}Range", f(sub["Average prediction"].max() - sub["Average prediction"].min(), 3 if tgt == "magnitude" else 2))
    hi = sub.loc[sub["Average prediction"].idxmax()]
    M(f"PdpTwoD{k}MaxLon", f(hi["Grid value"] if "lon" in str(sub.Feature.iloc[0]).split(",")[0].lower() else hi["Grid value 2"], 2))
    M(f"PdpTwoD{k}MaxLat", f(hi["Grid value 2"] if "lon" in str(sub.Feature.iloc[0]).split(",")[0].lower() else hi["Grid value"], 2))
mdi = pd.read_csv(RES / "xai_rf_mdi_importance.csv").set_index("Feature")
pim = pd.read_csv(RES / "xai_rf_permutation_importance.csv").set_index("Feature")
rho = mdi["MDI importance"].rank(ascending=False).corr(pim.loc[mdi.index, "Mean drop in macro F1"].rank(ascending=False))
M("SpearmanMdiPerm", f(rho))
M("PermTypeOther", f(pim.loc["type_Other", "Mean drop in macro F1"], 4)); M("PermYear", f(pim.loc["year", "Mean drop in macro F1"], 4))
M("PermTypeMw", f(pim.loc["type_Mw", "Mean drop in macro F1"], 4))
M("MdiLat", f(mdi.loc["latitude", "MDI importance"], 4)); M("MdiLon", f(mdi.loc["longitude", "MDI importance"], 4))
M("MdiTypeOtherRank", int(mdi.loc["type_Other", "Rank"])); M("MdiTypeOther", f(mdi.loc["type_Other", "MDI importance"], 4))
M("MdiHourSinRank", int(mdi.loc["hour_sin", "Rank"])); M("PermHourSinRank", int(pim.loc["hour_sin", "Rank"]))
gi = pd.read_csv(RES / "xai_rf_grouped_importance.csv").set_index("Group")
for grp, k in [("Magnitude type", "Type"), ("Time", "Time"), ("Location", "Loc"), ("Depth", "Depth"), ("Quality (rms)", "Rms")]:
    M(f"Grp{k}", f(gi.loc[grp, "Grouped drop in macro F1"], 4)); M(f"Grp{k}Sum", f(gi.loc[grp, "Sum of single-feature drops"], 4))
    M(f"Grp{k}Mdi", f(gi.loc[grp, "Sum of MDI"], 4))
rows = []
for feat in pim.sort_values("Rank").index[:8]:
    rows.append([feat.replace("_", "\\_"), str(int(pim.loc[feat, "Rank"])), f(pim.loc[feat, "Mean drop in macro F1"], 4),
                 str(int(mdi.loc[feat, "Rank"])), f(mdi.loc[feat, "MDI importance"], 4)])
write_table("rf_importance", "lcccc", ["Feature", "Perm.\\ rank", "$\\Delta$F1$_m$", "MDI rank", "MDI"], rows)

# =================================================================================================================
lines = ["% Generated by scripts/build_tables.py -- do not edit by hand."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MACROS.items()]
(GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
(GEN / "from_notebook_outputs.txt").write_text(
    "Macros parsed from printed notebook output (no CSV/JSON in results/ holds these numbers):\n"
    + "\n".join(f"{k}\t{MACROS[k]}\tnotebook {nb}" for k, nb in FROM_NOTEBOOK) + "\n")
print(f"wrote {len(MACROS)} macros and {len(list(GEN.glob('tab_*.tex')))} tables to {GEN}")
