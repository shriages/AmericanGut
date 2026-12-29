"""
Build GraPhlAn input files (a taxonomy tree + an annotation file) from your AGP data,
colouring each clade by whether it is more abundant in group A or group B of a covariate
(the "LEfSe-style" cladogram).

Inputs (from your preprocessing):
    abundance : DataFrame, taxa x samples, relative abundance in percent (614 x 13054)
    taxa_df   : DataFrame with taxonomy columns V2..V8 (kingdom .. species), rows aligned to abundance
    group     : Series indexed by sample ID (same IDs as abundance.columns), two levels, NaN allowed

Outputs: tree.txt and annot.txt, then run in the terminal:
    graphlan_annotate.py --annot annot.txt tree.txt tree.xml
    graphlan.py tree.xml cladogram.png --dpi 300 --size 8
"""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

RANKS = ["V2", "V3", "V4", "V5", "V6", "V7", "V8"]        # kingdom .. species
LABEL_RANKS = {"V6", "V7"}                                  # write labels on families and genera


def _clean(name):
    return str(name).strip().replace(".", "_").replace(" ", "_")


def lineages(taxa_df):
    """Each taxon -> its path of named ranks, cut at the first empty rank ('-')."""
    paths = []
    for _, row in taxa_df[RANKS].iterrows():
        path = []
        for r in RANKS:
            v = str(row[r]).strip()
            if v in ("-", "", "nan") or v.endswith("__"):
                break
            path.append(_clean(v))
        paths.append(path)
    return paths


def bh(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[order] = np.clip(q, 0, 1)
    return out


def make_graphlan_files(abundance, taxa_df, group, label_a, label_b,
                        color_a="#3b4cc0", color_b="#2e8b57",
                        q_cut=0.05, min_diff=0.0, min_mean=1e-4,
                        tree_file="tree.txt", annot_file="annot.txt"):
    """
    q_cut    : FDR cut-off for colouring a clade
    min_diff : also require |difference in median log10 abundance| > min_diff
               (with ~13,000 samples tiny differences are 'significant'; try 0.3–0.5)
    min_mean : clades rarer than this mean proportion are not tested (left white)
    """
    ra = abundance.values / 100.0                            # taxa x samples, proportions
    paths = lineages(taxa_df)

    # 1. every clade = every prefix of every lineage; clade abundance = sum of its taxa
    clade_rows = {}
    for i, path in enumerate(paths):
        for d in range(1, len(path) + 1):
            clade_rows.setdefault(tuple(path[:d]), []).append(i)
    clades = list(clade_rows)
    clade_ab = np.vstack([ra[clade_rows[c]].sum(0) for c in clades])     # clades x samples
    mean_ab = clade_ab.mean(1)

    # 2. two-group comparison per clade (Mann-Whitney on log abundance)
    g = group.reindex(abundance.columns)
    ia, ib = (g == label_a).values, (g == label_b).values
    print(f"{label_a}: {ia.sum()} samples | {label_b}: {ib.sum()} samples")
    logab = np.log10(clade_ab + 1e-6)
    pvals, diff = [], []
    for k in range(len(clades)):
        a, b = logab[k, ia], logab[k, ib]
        pvals.append(mannwhitneyu(a, b).pvalue if mean_ab[k] >= min_mean else 1.0)
        diff.append(np.median(a) - np.median(b) if np.median(a) != np.median(b) else a.mean() - b.mean())
    qvals = bh(pvals)

    # 3. tree file: one line per clade path, levels separated by '.'
    with open(tree_file, "w") as f:
        for c in clades:
            f.write(".".join(c) + "\n")

    # 4. annotation file
    size = 15 + 120 * (np.log10(mean_ab + 1e-6) + 6) / 6     # bigger marker = more abundant
    lines = [
        "clade_separation\t0.35",
        "branch_bracket_depth\t0.5",
        "branch_thickness\t1.0",
        "annotation_background_alpha\t0.2",
        "annotation_font_size\t5",
        "clade_marker_edge_width\t0.3",
        f"title\t{label_a} (blue) vs {label_b} (green)",
        "title_font_size\t10",
    ]
    n_a = n_b = 0
    for k, c in enumerate(clades):
        name = c[-1]
        lines.append(f"{name}\tclade_marker_size\t{size[k]:.1f}")
        if qvals[k] < q_cut and abs(diff[k]) > min_diff:
            col = color_a if diff[k] > 0 else color_b
            n_a += diff[k] > 0; n_b += diff[k] <= 0
            lines.append(f"{name}\tclade_marker_color\t{col}")
            if RANKS[len(c) - 1] in LABEL_RANKS:            # shaded label for families / genera
                short = name.split("__", 1)[-1].strip("[]")
                lines.append(f"{name}\tannotation\t{short}")
                lines.append(f"{name}\tannotation_background_color\t{col}")
        else:
            lines.append(f"{name}\tclade_marker_color\t#ffffff")
    with open(annot_file, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"{len(clades)} clades | higher in {label_a}: {n_a} | higher in {label_b}: {n_b}")
    return pd.DataFrame({"clade": [".".join(c) for c in clades], "mean_abundance": mean_ab,
                         "diff_log10_median": diff, "q": qvals}).sort_values("q")