#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 3 -- intra-ROI clone decomposition + dual-evidence 9p21/MTAP calls +
three-pillar validation.

Reads Stage-1 inputs and Stage-2 `extracted/` products (read-only), performs
Ward.D2 sub-cloning of each ROI on 39 autosomal-arm CNV profiles, aggregates
clone-level CNV + RNA evidence, assigns a DNA x MTAP RNA quadrant, and
runs sensitivity / regression / cis-trans validation.

Usage
-----
python scripts/03_call_9p21_mtap_clones.py \
    --sample-id sampleA --sample-dir results/sampleA \
    --config configs/default_config.yaml --tmp-dir tmp [--h5ad sampleA.h5ad]

Outputs (sample_dir/clonal_analysis, sample_dir/validation):
    all_clones_9p21_loss_calls.csv
    all_metacells_clone_assignments.csv
    roi_level_9p21_summary.csv
    infercnv_subcluster_9p21_summary.csv
    sensitivity_grid_results.csv, sensitivity_clone_stability.csv
    regression_and_delta9p_validation.csv, cis_chr9_gene_validation.csv
    single_cell_clone_assignments.csv.gz, trans_tme_clone_rings.csv,
    trans_tme_group_tests.csv, intrinsic_clone_scores.csv,
    intrinsic_pathway_tests.csv, within_roi_heterogeneous_tests.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import pan_cancer as pc  # noqa: E402

LAYER_ORDER_DEFAULT = pc.LAYER_ORDER


def pb_cp10k(gene_sum, total_sum):
    return 1e4 * float(gene_sum) / float(total_sum) if total_sum and total_sum > 0 else np.nan


def wmean(vals, w):
    vals = np.asarray(vals, float)
    w = np.asarray(w, float)
    m = np.isfinite(vals) & (w > 0)
    return float(np.sum(vals[m] * w[m]) / np.sum(w[m])) if m.sum() else np.nan


def gene_pseudobulk(df, gene):
    """CP10K from summed counts; fall back to mean of per-metacell CP10K."""
    c = "%s_counts" % gene
    if c in df.columns and "total_counts" in df.columns:
        tot = float(df["total_counts"].sum())
        return pb_cp10k(df[c].sum(), tot)
    c2 = "%s_cp10k" % gene
    if c2 in df.columns:
        v = pd.to_numeric(df[c2], errors="coerce").values
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else np.nan
    return np.nan


def cliffs_delta(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan, np.nan, (np.nan, np.nan)
    U, p = mannwhitneyu(x, y, alternative="two-sided")
    delta = 2.0 * U / (len(x) * len(y)) - 1.0
    return float(U), float(p), float(delta), (float(np.median(x)), float(np.median(y)))


def safe_ols_resid(y, cov, fit_mask=None):
    """OLS residuals with graceful rank / sample degradation.

    ``fit_mask`` optionally restricts the fitted (malignant baseline) set, e.g.
    to exclude normal differentiated epithelium; if it leaves too few samples the
    fit falls back to every clone with a finite response.
    """
    import statsmodels.api as sm
    y = np.asarray(y, float)
    finite_y = np.isfinite(y)
    if cov is None or cov.size == 0:
        cov = np.zeros((len(y), 0))
    cov = np.asarray(cov, float)
    # drop columns that are constant or mostly NaN
    keep = []
    for j in range(cov.shape[1]):
        col = cov[:, j]
        if np.isfinite(col).mean() < 0.5:
            continue
        if np.nanstd(col) < 1e-12:
            continue
        keep.append(j)
    cov = cov[:, keep] if keep else np.zeros((len(y), 0))
    cov = np.where(np.isfinite(cov), cov, 0.0)
    if fit_mask is None:
        fit_mask = np.ones(len(y), dtype=bool)
    else:
        fit_mask = np.asarray(fit_mask, dtype=bool)
    fitmask = finite_y & fit_mask
    if fitmask.sum() < cov.shape[1] + 3:
        fitmask = finite_y
    if fitmask.sum() < 3:
        return np.full(len(y), np.nan)
    Xf = sm.add_constant(cov[fitmask], has_constant="add")
    yf = y[fitmask]
    try:
        mod = sm.OLS(yf, Xf).fit()
        Xall = sm.add_constant(cov, has_constant="add")
        resid = y - Xall @ np.asarray(mod.params)
        r = np.asarray(mod.resid)
        rmean, rstd = float(np.mean(r)), float(np.std(r, ddof=0))
        return (resid - rmean) / rstd if rstd > 0 else np.full(len(y), np.nan)
    except Exception:
        mu = np.nanmean(y[fitmask])
        sd = np.nanstd(y[fitmask])
        return (y - mu) / sd if sd > 0 else np.full(len(y), np.nan)


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description="Stage 3: clone calling + 9p21 validation")
    ap.add_argument("--sample-id", default="sample")
    ap.add_argument("--sample-dir", default=None,
                    help="Root with inputs/, infercnv/, (optional) clonal_analysis")
    ap.add_argument("--inputs-dir", default=None)
    ap.add_argument("--infercnv-dir", default=None)
    ap.add_argument("--out-dir", default=None, help="clonal_analysis dir")
    ap.add_argument("--val-dir", default=None)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--h5ad", default=None, help="optional, for intrinsic pathway scores")
    ap.add_argument("--no-tme", action="store_true", help="skip single-cell TME ring analysis")
    args = ap.parse_args()

    tmp_dir = common.resolve_tmp_dir(args.tmp_dir)
    log = common.Logger(args.sample_id, os.path.join(tmp_dir, "logs", "%s_stage3.log" % args.sample_id))
    default_cfg = Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml"
    cfg = common.load_config_with_defaults(args.config, default_cfg)
    get = lambda k, d=None: common.cfg_get(cfg, k, d)  # noqa: E731

    if args.sample_dir:
        inputs_dir = args.inputs_dir or os.path.join(args.sample_dir, "inputs")
        infercnv_dir = args.infercnv_dir or os.path.join(args.sample_dir, "infercnv")
        cla = args.out_dir or os.path.join(args.sample_dir, "clonal_analysis")
        val = args.val_dir or os.path.join(args.sample_dir, "validation")
    else:
        if not (args.inputs_dir and args.infercnv_dir and args.out_dir):
            raise SystemExit("Provide --sample-dir or --inputs-dir/--infercnv-dir/--out-dir")
        inputs_dir, infercnv_dir = args.inputs_dir, args.infercnv_dir
        cla, val = args.out_dir, (args.val_dir or os.path.join(os.path.dirname(args.out_dir.rstrip("/")), "validation"))
    ex = os.path.join(infercnv_dir, "extracted")
    for d in (cla, val):
        common.ensure_dir(d)

    seed = int(get("seed", 1))
    np.random.seed(seed)

    LAYER_ORDER = get("classification.layer_order", LAYER_ORDER_DEFAULT) or LAYER_ORDER_DEFAULT
    if set(LAYER_ORDER) != set(pc.LAYER_ORDER):
        raise ValueError("Use the schema-v2 four-quadrant labels; see README migration notes")
    # Ordering in figures may be configured; evidence semantics never depend on it.
    LAYER_ORDER = list(pc.LAYER_ORDER)
    if get("classification.cdkn2a_cp10k_thr") is not None:
        raise ValueError("Absolute CDKN2A CP10k calling was removed; use relative baseline ratios")

    core_genes = get("target.core_genes", ["MTAP", "CDKN2A", "CDKN2B"]) or ["MTAP", "CDKN2A", "CDKN2B"]
    G_MTAP = get("classification.mtap_gene", core_genes[0] if core_genes else "MTAP")
    G_CDK = get("classification.cdk_genes", [g for g in core_genes if g != G_MTAP][:2]) or ["CDKN2A", "CDKN2B"]
    G_C2A = G_CDK[0] if G_CDK else "CDKN2A"
    if G_MTAP not in core_genes:
        raise ValueError("classification.mtap_gene must be included in target.core_genes")
    if get("target.chr", "chr9") != "chr9":
        raise ValueError("The 9p21/MTAP caller requires target.chr=chr9")

    # clustering params
    min_cells = int(get("clustering.min_cells_per_core", 25))
    min_cluster = int(get("clustering.min_cluster_size", 10))
    K_CAND = get("clustering.K_candidates", [2, 3, 4]) or [2, 3, 4]
    SIL_MIN = float(get("clustering.silhouette_min", 0.15))
    KNN = int(get("clustering.spatial_knn", 6))
    W_SIL = float(get("clustering.score_sil_weight", 0.6))
    W_PUR = float(get("clustering.score_purity_weight", 0.4))

    log("=== Stage 3: clone calling (%s) ===", args.sample_id)

    # ------------------------------------------------------------------ load
    meta = pd.read_csv(os.path.join(inputs_dir, "metacell_metadata.csv"))
    manifest_path = os.path.join(inputs_dir, "preparation_manifest.json")
    if not os.path.exists(manifest_path):
        raise ValueError("Stage-1 platform/purity provenance is missing; rerun Stage 1 with schema v2")
    with open(manifest_path) as fh:
        context = json.load(fh)
    for col in ("tumor_fraction", "tumor_rna_fraction", "normal_fraction"):
        if col not in meta:
            raise ValueError("Missing %s; rerun Stage 1" % col)
    cnv = pd.read_csv(os.path.join(ex, "metacell_cnv_summary.csv"))
    arm_pre = pd.read_csv(os.path.join(ex, "arm_cnv_pre_denoise.csv.gz"))
    tchr_file = os.path.join(ex, "chr9_genes_pre_denoise.csv.gz")
    if not os.path.exists(tchr_file):
        tchr_file = os.path.join(ex, "targetchr_genes_pre_denoise.csv.gz")
    tchr_pre = pd.read_csv(tchr_file)
    ret_file = os.path.join(ex, "retained_chr9_genes.csv")
    if not os.path.exists(ret_file):
        ret_file = os.path.join(ex, "retained_targetchr_genes.csv")
    ret = pd.read_csv(ret_file)
    # Same-arm flanks exclude the target interval; chr9q is descriptive only.
    target_mask = ret["in_target_region"].map(common.as_bool)
    flank_genes = ret.loc[(ret["arm"] == "p") & ~target_mask, "gene"]
    target_genes = ret.loc[target_mask, "gene"]
    gene_matrix = tchr_pre.set_index("gene")
    flanks = gene_matrix.index.intersection(flank_genes)
    if "chr9p_flank_cnv_pre" not in cnv:
        flank_values = gene_matrix.loc[flanks].apply(pd.to_numeric, errors="coerce").mean(axis=0)
        cnv["chr9p_flank_cnv_pre"] = cnv["metacell_id"].map(flank_values)
    cnv["n_flank_genes"] = len(flanks)
    cnv["n_target_genes"] = len(gene_matrix.index.intersection(target_genes))
    subtr = None
    if os.path.exists(os.path.join(ex, "SpatialInferCNV_subtrees.csv")):
        try:
            subtr = pd.read_csv(os.path.join(ex, "SpatialInferCNV_subtrees.csv"))
        except Exception:
            subtr = None

    meta["epi"] = ~meta["is_reference"].astype(bool)
    epi_meta = meta[meta["epi"]].copy().reset_index(drop=True)
    ref_meta = meta[~meta["epi"]].copy()
    log("units total=%d observations=%d ref=%d ; ROIs=%d",
        len(meta), len(epi_meta), len(ref_meta), epi_meta["roi_id"].nunique())

    merge_cols = [c for c in ["metacell_id", "infercnv_subcluster", "chr9p21_cnv_pre", "chr9p21_cnv_den",
                              "chr9p_cnv_pre", "chr9q_cnv_pre", "chr9p_cnv_den", "chr9q_cnv_den",
                              "hmm_9p21_mean_state", "hmm_9p21_loss_frac", "hmm_9p_loss_frac",
                              "genome_cnv_burden_pre", "genome_cnv_burden_den", "chr9p_flank_cnv_pre",
                              "n_flank_genes", "n_target_genes", "pre_denoise_available"] if c in cnv.columns]
    epi = epi_meta.merge(cnv[merge_cols], on="metacell_id", how="left", validate="one_to_one")
    if epi["chr9p21_cnv_pre"].isna().any():
        raise SystemExit("Missing chr9p21 CNV for some observed metacells; check Stage 2 output.")
    if "infercnv_subcluster" not in epi.columns:
        epi["infercnv_subcluster"] = np.nan

    cnv_ref = cnv[cnv["metacell_id"].isin(ref_meta["metacell_id"])]
    REF_MEAN = float(cnv_ref["chr9p21_cnv_pre"].mean())
    REF_STD = float(cnv_ref["chr9p21_cnv_pre"].std(ddof=0))
    if not np.isfinite(REF_STD) or REF_STD <= 0:
        REF_STD = 1e-6
    log("ref chr9p21_cnv_pre mean=%.4f std=%.4f (n=%d)", REF_MEAN, REF_STD, len(cnv_ref))

    epi["z_9p21_vs_ref"] = (epi["chr9p21_cnv_pre"] - REF_MEAN) / REF_STD
    epi["delta_9p21_minus_9q"] = epi["chr9p21_cnv_pre"] - epi["chr9q_cnv_pre"]
    epi = pc.add_cnv_evidence(epi, cnv_ref, cfg)
    epi["mc_dna_loss"] = epi["dna_9p21_loss"]

    # pseudobulk references -- one diploid baseline per core gene so that each
    # gene's ratio is normalised against its own reference expression.
    slide_ref_by_gene = {g: gene_pseudobulk(ref_meta, g) for g in core_genes}
    core_ref_by_gene = {g: {r: gene_pseudobulk(dd, g) for r, dd in ref_meta.groupby("roi_id")}
                        for g in core_genes}
    epi_med = {g: gene_pseudobulk(epi, g) for g in core_genes}

    # ------------------------------------------------------------------ clustering
    log("[%s] intra-ROI Ward.D2 clustering ...", "cluster")
    ARMS = [c for c in arm_pre.columns if c != "metacell_id"]
    arm_pre = arm_pre.set_index("metacell_id")
    missing_arms = set(epi["metacell_id"]) - set(arm_pre.index)
    if missing_arms:
        raise ValueError("Missing arm CNV profiles for %d observation units" % len(missing_arms))
    for a in ARMS:
        arm_pre[a] = pd.to_numeric(arm_pre[a], errors="coerce")
    xy_of = epi.set_index("metacell_id")[["x_mean", "y_mean"]]

    def spatial_6nn_purity(xy, labels, k=KNN):
        n = len(xy)
        if n < 3:
            return 1.0
        kk = min(k, n - 1)
        _, idx = cKDTree(xy).query(xy, k=kk + 1)
        idx = idx[:, 1:]
        return float((labels[idx] == labels[:, None]).mean())

    def cluster_core(ids):
        ids = [i for i in ids if i in arm_pre.index]
        n = len(ids)
        if n < min_cells or n < 12:
            return np.zeros(n, dtype=np.int64), 1, np.nan, 1.0, "small"
        # Some targeted panels cover no genes on a particular chromosome arm.
        usable = [arm for arm in ARMS if arm_pre.loc[ids, arm].notna().any()]
        if not usable:
            return np.zeros(n, dtype=np.int64), 1, np.nan, 1.0, "no_covered_arms"
        X = arm_pre.loc[ids, usable].values.astype(float)
        # impute any missing arm means with the column median
        if np.isnan(X).any():
            colmed = np.nanmedian(X, axis=0)
            inds = np.where(np.isnan(X))
            X[inds] = np.take(colmed, inds[1])
        xy = xy_of.loc[ids].values.astype(float)
        Xs = StandardScaler().fit_transform(X)
        cand = []
        for K in K_CAND:
            K = int(K)
            if K < 2 or n <= K or n < K * min_cluster:
                continue
            lab = AgglomerativeClustering(n_clusters=K, linkage="ward").fit_predict(Xs)
            if np.bincount(lab, minlength=K).min() < min_cluster:
                continue
            try:
                sil = float(silhouette_score(Xs, lab))
            except Exception:
                continue
            cand.append((K, lab, sil, spatial_6nn_purity(xy, lab)))
        if not cand or max(c[2] for c in cand) < SIL_MIN:
            return np.zeros(n, dtype=np.int64), 1, (max((c[2] for c in cand), default=np.nan)), 1.0, "silhouette"
        best = max(cand, key=lambda c: (W_SIL * c[2] + W_PUR * c[3]))
        return best[1].astype(np.int64), best[0], best[2], best[3], "score"

    core_K, core_sil, core_pur, core_how = {}, {}, {}, {}
    clone_of_mc = {}
    for roi, d in epi.groupby("roi_id", sort=True):
        ids = [m for m in d["metacell_id"].tolist() if m in arm_pre.index]
        lab, K, sil, pur, how = cluster_core(ids)
        core_K[roi], core_sil[roi], core_pur[roi], core_how[roi] = K, sil, pur, how
        sizes = np.bincount(lab, minlength=max(K, int(lab.max()) + 1))
        order = np.argsort(-sizes, kind="stable")
        remap = {old: new for new, old in enumerate(order)}
        for i, mid in enumerate(ids):
            clone_of_mc[mid] = "%s_c%d" % (roi, remap[int(lab[i])] + 1)
    epi["clone_id"] = epi["metacell_id"].map(clone_of_mc)
    epi["K_core"] = epi["roi_id"].map(core_K)
    log("  K distribution: %s", dict(pd.Series(list(core_K.values())).value_counts().sort_index()))

    # per-metacell clone purity
    mc_purity = {}
    for roi, dc in epi.groupby("roi_id", sort=True):
        xy = dc[["x_mean", "y_mean"]].values.astype(float)
        labels = dc["clone_id"].values
        kk = min(KNN, len(dc) - 1)
        if kk < 1:
            for mid in dc["metacell_id"]:
                mc_purity[mid] = 1.0
            continue
        _, idx = cKDTree(xy).query(xy, k=kk + 1)
        frac = (labels[idx[:, 1:]] == labels[:, None]).mean(axis=1)
        for mid, f in zip(dc["metacell_id"], frac):
            mc_purity[mid] = float(f)
    epi["spatial_6nn_self_frac"] = epi["metacell_id"].map(mc_purity)

    # derived cp10k for markers that may lack a cp10k column
    for g in ["MKI67", "ERBB2", "CLDN18", "EPCAM"]:
        ccol = "%s_counts" % g
        if ccol in epi.columns and "%s_cp10k" % g not in epi.columns:
            epi["%s_cp10k" % g] = np.where(epi["total_counts"] > 0,
                                           1e4 * epi[ccol] / epi["total_counts"], np.nan)

    # ------------------------------------------------------------------ subtree map
    subtr_by_tree = {}
    if subtr is not None and {"tree_id", "Node", "Barcode"}.issubset(subtr.columns):
        for tid, d in subtr.groupby("tree_id"):
            subtr_by_tree[str(tid)] = d.groupby("Node")["Barcode"].apply(lambda s: frozenset(s)).to_dict()

    def best_subtree(ids_set, group_name):
        tree = subtr_by_tree.get(group_name) or subtr_by_tree.get(str(group_name))
        if not tree:
            return "", np.nan, 0
        best = ("", -1.0, 0)
        for node, tips in tree.items():
            inter = len(ids_set & tips)
            union = len(ids_set | tips)
            j = inter / union if union else 0.0
            if j > best[1]:
                best = (node, j, len(tips))
        return best

    # ------------------------------------------------------------------ clone aggregation
    log("[%s] clone aggregation ...", "clone")
    core_epi_cells = epi.groupby("roi_id")["n_cells"].sum().to_dict()
    rows = []
    for clone, d in epi.groupby("clone_id", sort=True):
        roi = d["roi_id"].iloc[0]
        ids = set(d["metacell_id"])
        n_mc = len(d)
        n_cells = int(d["n_cells"].sum())
        med_genes = float(d["n_genes_detected"].median())
        mean_genes = float(d["n_genes_detected"].mean())
        tot_sum = float(d["total_counts"].sum())
        # subcluster correspondence
        sc_ok = d["infercnv_subcluster"].notna().any()
        if sc_ok:
            vc = d["infercnv_subcluster"].value_counts()
            top_sc, top_frac = vc.index[0], float(vc.iloc[0] / n_mc)
        else:
            top_sc, top_frac = "", np.nan
        node, jac, ntips = best_subtree(ids, d["group_name"].iloc[0])
        row = dict(
            roi_id=roi, core_id=roi, clone_id=clone,
            K_core=core_K.get(roi), core_silhouette=core_sil.get(roi), core_K_rule=core_how.get(roi),
            n_mc=n_mc, n_cells=n_cells,
            n_observation_items=n_cells, count_unit="spots" if context["spatial_unit"] == "spot" else "cells",
            frac_core_epi=(n_cells / core_epi_cells[roi]) if core_epi_cells.get(roi) else np.nan,
            med_genes=med_genes, mean_genes=mean_genes,
            spatial_6nn_purity=float(d["spatial_6nn_self_frac"].mean()),
            frac_invasive_prolif=wmean(d["frac_invasive"] + d["frac_prolif"], d["n_cells"]),
            frac_diff_epi=wmean(d["frac_diff"], d["n_cells"]),
            EPCAM_cp10k=gene_pseudobulk(d, "EPCAM"), CLDN18_cp10k=gene_pseudobulk(d, "CLDN18"),
            MKI67_cp10k=gene_pseudobulk(d, "MKI67"), ERBB2_cp10k=gene_pseudobulk(d, "ERBB2"),
            chr9p21_cnv_pre=float(d["chr9p21_cnv_pre"].mean()),
            chr9p21_cnv_den=float(d["chr9p21_cnv_den"].mean()) if d["chr9p21_cnv_den"].notna().any() else np.nan,
            chr9p_cnv_pre=float(d["chr9p_cnv_pre"].mean()), chr9q_cnv_pre=float(d["chr9q_cnv_pre"].mean()),
            chr9p21_cnv_pre_median=float(d["chr9p21_cnv_pre"].median()),
            chr9p21_cnv_den_median=float(d["chr9p21_cnv_den"].median()) if d["chr9p21_cnv_den"].notna().any() else np.nan,
            chr9p_cnv_pre_median=float(d["chr9p_cnv_pre"].median()),
            chr9q_cnv_pre_median=float(d["chr9q_cnv_pre"].median()),
            hmm_9p21_loss_frac=float(d["hmm_9p21_loss_frac"].mean()),
            hmm_9p_loss_frac=float(d["hmm_9p_loss_frac"].mean()),
            hmm_9p21_mean_state=float(d["hmm_9p21_mean_state"].mean()),
            chr9p_flank_cnv_pre=float(d["chr9p_flank_cnv_pre"].mean()),
            chr9p_flank_cnv_pre_median=float(d["chr9p_flank_cnv_pre"].median()),
            n_flank_genes=int(d["n_flank_genes"].min()), n_target_genes=int(d["n_target_genes"].min()),
            pre_denoise_available=bool(d.get("pre_denoise_available", pd.Series(True, index=d.index)).all()),
            tumor_fraction=(wmean(d["tumor_fraction"], d["n_cells"]) if d["tumor_fraction"].notna().all() else np.nan),
            tumor_rna_fraction=(wmean(d["tumor_rna_fraction"], d["total_counts"]) if d["tumor_rna_fraction"].notna().all() else np.nan),
            normal_fraction=wmean(d["normal_fraction"], d["n_cells"]),
            differentiation_score=wmean(pc.numeric(d, "differentiation_score"), d["n_cells"]),
            platform=context["platform"], spatial_unit=context["spatial_unit"],
            genome_cnv_burden_pre=float(d["genome_cnv_burden_pre"].mean()),
            genome_cnv_burden_den=float(d["genome_cnv_burden_den"].mean()),
            top_subcluster=top_sc, top_subcluster_frac=top_frac,
            best_subtree_node=node, best_subtree_jaccard=jac, best_subtree_n_tips=ntips,
        )
        for g in core_genes:
            cp = gene_pseudobulk(d, g)
            em = epi_med.get(g, np.nan)
            core_ref_g = core_ref_by_gene[g].get(roi, slide_ref_by_gene[g])
            slide_ref_g = slide_ref_by_gene[g]
            row["%s_cp10k" % g] = cp
            row["%s_1kG" % g] = (1000.0 * (float(d["%s_counts" % g].sum()) / n_mc) / mean_genes
                                 if ("%s_counts" % g in d.columns and mean_genes > 0) else np.nan)
            row["%s_ratio_vs_core_ref" % g] = (cp / core_ref_g if (np.isfinite(core_ref_g) and core_ref_g > 0 and np.isfinite(cp)) else np.nan)
            row["%s_ratio_vs_slide_ref" % g] = (cp / slide_ref_g if (np.isfinite(slide_ref_g) and slide_ref_g > 0 and np.isfinite(cp)) else np.nan)
            row["%s_ratio_vs_epi_med" % g] = (cp / em if (np.isfinite(em) and em > 0 and np.isfinite(cp)) else np.nan)
        for g in get("regression.purity_markers", []):
            row[g + "_cp10k"] = gene_pseudobulk(d, g)
        for region in ("chr9p21", "chr9p", "chr9q", "chr9p_flank"):
            row[region + "_unit_median_call"] = float(d[region + "_cnv_call"].median())
        rows.append(row)
    clones = pd.DataFrame(rows)
    clones["delta_9p21_minus_9q"] = clones["chr9p21_cnv_pre"] - clones["chr9q_cnv_pre"]
    clones["z_9p21_vs_ref"] = (clones["chr9p21_cnv_pre_median"] - REF_MEAN) / REF_STD
    clones["z_9p21_vs_ref_mean"] = (clones["chr9p21_cnv_pre"] - REF_MEAN) / REF_STD
    clones = pc.add_cnv_evidence(clones, cnv_ref, cfg)
    clones = pc.add_expression_evidence(clones, epi, ref_meta, core_genes, cfg)
    log("  clones: %d across %d ROIs", len(clones), clones["roi_id"].nunique())

    # ------------------------------------------------------------------ OLS residuals
    log("[%s] OLS depth/purity/differentiation residuals ...", "clone")
    cov_parts, cov_names = [], []
    if "med_genes" in clones.columns:
        cov_parts.append(np.log(clones["med_genes"].clip(lower=1.0).values)); cov_names.append("log_med_genes")
    if clones["tumor_fraction"].notna().all():
        cov_parts.append(clones["tumor_fraction"].values); cov_names.append("tumor_cell_fraction")
    for marker in get("regression.purity_markers", []):
        column = marker + "_cp10k"
        if column in clones and clones[column].notna().all():
            cov_parts.append(np.log1p(clones[column].clip(lower=0).values)); cov_names.append(column)
    if get("regression.differentiation_col") and clones["differentiation_score"].notna().all():
        cov_parts.append(clones["differentiation_score"].values); cov_names.append("calibrated_differentiation")
    cov = np.column_stack(cov_parts) if cov_parts else np.zeros((len(clones), 0))
    baseline_mask = (clones["normal_fraction"].values < float(get("classification.normal_fraction_thr", 0.8)))
    for g in core_genes:
        y = np.log1p(clones["%s_cp10k" % g].clip(lower=0).values)
        clones["%s_ols_resid_z" % g] = safe_ols_resid(y, cov, fit_mask=baseline_mask)
    log("  covariates: %s ; baseline fit set=%d/%d",
        ",".join(cov_names) if cov_names else "<intercept only>", int(baseline_mask.sum()), len(clones))

    # ------------------------------------------------------------------ classification
    log("[%s] dual-evidence layer assignment ...", "classify")
    clones = pc.assign_layers(clones, cfg, G_MTAP, G_CDK)
    clone_layer = clones.set_index("clone_id")["layer"].to_dict()
    epi["layer"] = epi["clone_id"].map(clone_layer)
    log("  layer counts: %s", clones["layer"].value_counts().reindex(LAYER_ORDER).to_dict())

    # ------------------------------------------------------------------ write clone tables
    base_cols = ["roi_id", "clone_id", "layer", "call_status", "confidence", "DNA_9p21_loss", "RNA_MTAP_depleted",
                 "dna_9p21_loss", "K_core", "core_silhouette", "core_K_rule",
                 "platform", "spatial_unit", "tumor_fraction", "tumor_rna_fraction", "normal_fraction",
                 "cnv_evaluable", "rna_evaluable", "cnv_scope", "cnv_support", "cnv_purity_model", "rna_purity_model",
                 "call_reason", "reference_lineage_fallback", "normal_annotation_cnv_conflict", "dosage_interpretation",
                 "chr9p21_cnv_call", "chr9p21_z_observed", "chr9p_cnv_call", "chr9q_cnv_call",
                 "chr9p_flank_cnv_pre", "target_minus_9p_flank", "n_target_genes", "n_flank_genes",
                 "MTAP_low", "CDK_low",
                 "n_mc", "n_cells", "n_observation_items", "count_unit", "frac_core_epi", "med_genes", "mean_genes", "spatial_6nn_purity",
                 "frac_invasive_prolif", "frac_diff_epi", "EPCAM_cp10k", "CLDN18_cp10k", "MKI67_cp10k", "ERBB2_cp10k",
                 "chr9p21_cnv_pre", "chr9p21_cnv_den", "chr9p_cnv_pre", "chr9q_cnv_pre",
                 "chr9p21_cnv_pre_median", "chr9p21_cnv_den_median", "chr9p_cnv_pre_median", "chr9q_cnv_pre_median",
                 "delta_9p21_minus_9q", "z_9p21_vs_ref", "z_9p21_vs_ref_mean",
                 "hmm_9p21_loss_frac", "hmm_9p_loss_frac", "hmm_9p21_mean_state",
                 "genome_cnv_burden_pre", "genome_cnv_burden_den",
                 "top_subcluster", "top_subcluster_frac", "best_subtree_node", "best_subtree_jaccard",
                 "best_subtree_n_tips"]
    gene_cols = []
    for g in core_genes:
        gene_cols += ["%s_cp10k" % g, "%s_1kG" % g, "%s_ratio_vs_core_ref" % g,
                      "%s_ratio_vs_slide_ref" % g, "%s_ratio_vs_epi_med" % g, "%s_ols_resid_z" % g,
                      g + "_baseline_cp10k", g + "_baseline_source", g + "_background_cp10k", g + "_ratio_call", g + "_ratio_unclipped"]
    out_cols = [c for c in base_cols + gene_cols if c in clones.columns]
    clones[out_cols].to_csv(os.path.join(cla, "all_clones_9p21_loss_calls.csv"), index=False)

    mc_cols = [c for c in ["metacell_id", "roi_id", "clone_id", "layer", "x_mean", "y_mean", "n_cells",
                           "infercnv_subcluster", "chr9p21_cnv_pre", "z_9p21_vs_ref",
                           "delta_9p21_minus_9q", "hmm_9p21_loss_frac",
                           "%s_cp10k" % G_MTAP, "%s_cp10k" % G_C2A] if c in epi.columns]
    epi[mc_cols].to_csv(os.path.join(cla, "all_metacells_clone_assignments.csv"), index=False)

    # ------------------------------------------------------------------ ROI summary
    roi_rows = []
    for roi, d in clones.groupby("roi_id", sort=True):
        n_epi = core_epi_cells.get(roi, np.nan)
        row = dict(roi_id=roi, n_epi_mc=int(d["n_mc"].sum()), n_epi_cells=int(n_epi) if np.isfinite(n_epi) else 0,
                   K_core=int(d["K_core"].iloc[0]) if pd.notna(d["K_core"].iloc[0]) else 1,
                   core_silhouette=d["core_silhouette"].iloc[0], n_clones=len(d))
        for L in LAYER_ORDER:
            sub = d[d["layer"] == L]
            row["n_clones_%s" % L] = len(sub)
            row["frac_epi_cells_%s" % L] = (sub["n_cells"].sum() / n_epi) if (n_epi and np.isfinite(n_epi)) else np.nan
            row["frac_observation_items_%s" % L] = row["frac_epi_cells_%s" % L]
        row["n_unclassified_clones"] = int((d["call_status"] != "Classified").sum())
        row["n_observation_units"] = int(d["n_mc"].sum())
        row["n_observation_cells"] = row["n_epi_cells"]
        dom = d.groupby("layer")["n_cells"].sum().sort_values(ascending=False)
        row["dominant_layer"] = dom.index[0] if len(dom) else ""
        has_loss = bool(d["dna_9p21_loss"].any())
        has_intact = bool((d["layer"] == pc.NO_LOSS_LAYER).any())
        row["has_9p21_loss"] = has_loss
        row["has_intact_malignant"] = has_intact
        row["has_both_loss_and_intact"] = has_loss and has_intact
        nlm = int(epi.loc[epi["roi_id"] == roi, "mc_dna_loss"].sum())
        nim = int(epi.loc[epi["roi_id"] == roi, "cnv_no_loss_detected"].sum())
        row["n_loss_metacells"] = nlm
        row["n_intact_metacells"] = nim
        row["n_unresolved_metacells"] = int((epi["roi_id"] == roi).sum()) - nlm - nim
        row["has_both_loss_and_intact_metacells"] = bool(nlm >= 10 and nim >= 10)
        roi_rows.append(row)
    roi_sum = pd.DataFrame(roi_rows)
    roi_sum.to_csv(os.path.join(cla, "roi_level_9p21_summary.csv"), index=False)
    roi_sum.to_csv(os.path.join(cla, "core_level_9p21_summary.csv"), index=False)  # backward-compatible alias

    # ------------------------------------------------------------------ native subcluster summary
    if epi["infercnv_subcluster"].notna().any():
        sub_rows = []
        for (roi, sc), d in epi[epi["infercnv_subcluster"].notna()].groupby(["roi_id", "infercnv_subcluster"]):
            if len(d) < 10:
                continue
            cnv_mean = float(d["chr9p21_cnv_pre"].mean())
            sub_rows.append(dict(
                roi_id=roi, infercnv_subcluster=sc, n_mc=len(d), n_cells=int(d["n_cells"].sum()),
                chr9p21_cnv_pre_mean=cnv_mean, chr9p21_cnv_pre_median=float(d["chr9p21_cnv_pre"].median()),
                delta_9p21_minus_9q=cnv_mean - float(d["chr9q_cnv_pre"].mean()),
                z_9p21_vs_ref_median=(float(d["chr9p21_cnv_pre"].median()) - REF_MEAN) / REF_STD,
                hmm_9p21_loss_frac_mean=float(d["hmm_9p21_loss_frac"].mean()),
                n_metacells_dna_loss=int(d["mc_dna_loss"].sum()),
                n_focal_like_units=int((d["dna_9p21_loss"] & (d["cnv_scope"] == "focal_like")).sum())))
        pd.DataFrame(sub_rows).to_csv(os.path.join(cla, "infercnv_subcluster_9p21_summary.csv"), index=False)

    # ------------------------------------------------------------------ PILLAR 1: sensitivity
    log("[%s] PILLAR 1 sensitivity grid ...", "pillar1")
    cnv_grid = get("sensitivity.cnv_grid", [0.88, 0.90, 0.92, 0.93, 0.95])
    mt_grid = get("sensitivity.mtap_grid", [0.25, 0.35, 0.45])
    hm_grid = get("sensitivity.hmm_grid", [0.20, 0.30, 0.50])
    def classify_grid(cthr, mthr, hthr):
        grid_cfg = common._deep_merge(cfg, {"classification": {
            "cnv_thr": float(cthr), "mtap_ratio_thr": float(mthr), "hmm_thr": float(hthr)}})
        assessed = pc.add_cnv_evidence(clones, cnv_ref, grid_cfg)
        assessed = pc.assign_layers(assessed, grid_cfg, G_MTAP, G_CDK)
        return assessed

    grid_rows, codel_hits, dna_hits, same_label_hits = [], {}, {}, {}
    n_combos = 0
    for cthr in cnv_grid:
        for mthr in mt_grid:
            for hthr in hm_grid:
                n_combos += 1
                assessed = classify_grid(cthr, mthr, hthr)
                d_ = assessed["dna_9p21_loss"].values
                cdel = (assessed["layer"] == "9p21_MTAP_CoDel").values
                for cid in clones.loc[cdel, "clone_id"]:
                    codel_hits[cid] = codel_hits.get(cid, 0) + 1
                for cid in clones.loc[assessed["layer"].values == clones["layer"].values, "clone_id"]:
                    same_label_hits[cid] = same_label_hits.get(cid, 0) + 1
                for cid in clones.loc[d_, "clone_id"]:
                    dna_hits[cid] = dna_hits.get(cid, 0) + 1
                record = dict(cnv_thr=cthr, mtap_thr=mthr, hmm_thr=hthr,
                              n_dna_loss=int(d_.sum()), n_codel=int(cdel.sum()),
                              n_unclassified=int((assessed["call_status"] != "Classified").sum()),
                              codel_clones=";".join(clones.loc[cdel, "clone_id"]))
                record.update({"n_" + label: int((assessed["layer"] == label).sum()) for label in pc.LAYER_ORDER})
                grid_rows.append(record)
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(os.path.join(val, "sensitivity_grid_results.csv"), index=False)
    stab = clones[["roi_id", "clone_id", "layer", "dna_9p21_loss", "chr9p21_cnv_pre", "z_9p21_vs_ref",
                   "hmm_9p21_loss_frac"]].copy()
    stab["n_combos_codel"] = stab["clone_id"].map(lambda c: codel_hits.get(c, 0))
    stab["frac_combos_codel"] = stab["n_combos_codel"] / max(1, n_combos)
    stab["n_combos_same_label"] = stab["clone_id"].map(lambda c: same_label_hits.get(c, 0))
    stab["frac_combos_same_label"] = stab["n_combos_same_label"] / max(1, n_combos)
    stab["n_combos_any_dna"] = stab["clone_id"].map(lambda c: dna_hits.get(c, 0))
    stab["frac_combos_any_dna"] = stab["n_combos_any_dna"] / max(1, n_combos)
    stab.to_csv(os.path.join(val, "sensitivity_clone_stability.csv"), index=False)

    # ------------------------------------------------------------------ PILLAR 2: regression + delta
    log("[%s] PILLAR 2 OLS/delta validation ...", "pillar2")
    INTACT = pc.NO_LOSS_LAYER
    p2_rows = []
    intact_clones = clones[clones["layer"] == INTACT]
    resid_metrics = ["%s_ols_resid_z" % g for g in core_genes] + ["delta_9p21_minus_9q"]
    if len(intact_clones):
        for L in LAYER_ORDER[:-1]:
            sub = clones[clones["layer"] == L]
            if len(sub) == 0:
                continue
            for metric in resid_metrics:
                if metric not in clones.columns:
                    continue
                U, p, d, meds = cliffs_delta(sub[metric].values, intact_clones[metric].values)
                p2_rows.append(dict(comparison="%s_vs_%s" % (L, INTACT), layer=L, metric=metric,
                                    n_layer=len(sub), n_intact=len(intact_clones),
                                    median_layer=meds[0], median_intact=meds[1],
                                    mannwhitney_U=U, p_value=p, cliffs_delta=d))
    # Spearman structure across all clones
    def add_spear(a, b, scope="all"):
        if a not in clones.columns or b not in clones.columns:
            return
        x, y = clones[a].values, clones[b].values
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() >= 3:
            rho, p = spearmanr(x[m], y[m])
            p2_rows.append(dict(comparison="SPEARMAN", layer=scope, metric="%s~%s" % (a, b),
                                n_layer=int(m.sum()), n_intact=np.nan, median_layer=np.nan,
                                median_intact=np.nan, mannwhitney_U=np.nan, p_value=float(p),
                                cliffs_delta=float(rho)))
    add_spear("chr9p21_cnv_pre", "%s_ols_resid_z" % G_MTAP)
    add_spear("chr9p21_cnv_pre", "%s_ols_resid_z" % G_C2A)
    add_spear("%s_ols_resid_z" % G_MTAP, "%s_cp10k" % G_MTAP)
    pd.DataFrame(p2_rows).to_csv(os.path.join(val, "regression_and_delta9p_validation.csv"), index=False)

    # ------------------------------------------------------------------ PILLAR 3a: cis chr9
    log("[%s] PILLAR 3a cis target-chr validation ...", "pillar3a")
    cis_rows = []
    if {"gene", "arm"}.issubset(ret.columns) and len(intact_clones):
        tchr_pre = tchr_pre.set_index("gene")
        tchr_pre = tchr_pre.apply(pd.to_numeric, errors="coerce")
        mc2clone = epi.set_index("metacell_id")["clone_id"]
        gene_clone = {}
        for arm in ["p", "q"]:
            genes = ret.loc[ret["arm"] == arm, "gene"].tolist()
            genes = [g for g in genes if g in tchr_pre.index]
            if not genes:
                continue
            M = tchr_pre.loc[genes]
            cols = [c for c in M.columns if c in mc2clone.index]
            if not cols:
                continue
            grp = pd.Series(mc2clone.loc[cols].values, index=cols)
            agg = M[cols].T.groupby(grp).mean()
            for g in agg.columns:
                gene_clone[g] = agg[g]
        LOSS_LAYERS = pc.LOSS_LAYERS
        COMPOSITE = {"All_DNA_9p21_Loss": LOSS_LAYERS}
        groups = {L: [L] for L in LOSS_LAYERS}
        groups.update(COMPOSITE)
        from statsmodels.stats.multitest import multipletests
        intact_ids = intact_clones["clone_id"].tolist()
        for gname, members in groups.items():
            loss_ids = clones.loc[clones["layer"].isin(members), "clone_id"].tolist()
            if not loss_ids:
                continue
            tmp = []
            for g, ser in gene_clone.items():
                arm = ret.loc[ret["gene"] == g, "arm"]
                arm = arm.iloc[0] if len(arm) else ""
                in_region = bool(ret.loc[ret["gene"] == g, "in_target_region"].iloc[0]) if "in_target_region" in ret.columns and (ret["gene"] == g).any() else False
                xv = ser.reindex(loss_ids).values; yv = ser.reindex(intact_ids).values
                xv = xv[np.isfinite(xv)]; yv = yv[np.isfinite(yv)]
                if len(xv) >= 2 and len(yv) >= 2:
                    U, p = mannwhitneyu(xv, yv, alternative="two-sided")
                    m1, m2 = float(np.mean(xv)), float(np.mean(yv))
                else:
                    p, m1, m2 = np.nan, np.nan, np.nan
                tmp.append(dict(layer=gname, gene=g, arm=arm, in_target_region=in_region,
                                mean_layer=m1, mean_intact=m2,
                                diff=(m1 - m2) if (np.isfinite(m1) and np.isfinite(m2)) else np.nan,
                                mwu_p=p, n_layer=len(xv), n_intact=len(yv)))
            tmp = pd.DataFrame(tmp)
            pv = tmp["mwu_p"].values; fin = np.isfinite(pv)
            bh = np.full(len(pv), np.nan)
            if fin.sum():
                bh[fin] = multipletests(pv[fin], method="fdr_bh")[1]
            tmp["bh_fdr"] = bh
            cis_rows.append(tmp)
    cis = pd.concat(cis_rows, ignore_index=True) if cis_rows else pd.DataFrame(
        columns=["layer", "gene", "arm", "in_target_region", "mean_layer", "mean_intact", "diff", "mwu_p", "n_layer", "n_intact", "bh_fdr"])
    cis.to_csv(os.path.join(val, "cis_chr9_gene_validation.csv"), index=False)

    # ------------------------------------------------------------------ PILLAR 3b: TME rings
    cells_path = os.path.join(inputs_dir, "cell_to_metacell.csv.gz")
    cells = None
    epi_mask = None
    radii, neighborhood_mode = pc.neighborhood_settings(context, cfg)
    common.write_json(os.path.join(val, "neighborhood_manifest.json"), dict(
        **context, mode=neighborhood_mode, ring_radii_um=radii,
        enabled=bool(radii and not args.no_tme and common.as_bool(get("tme.enabled", True), True))))
    if radii and os.path.exists(cells_path) and not args.no_tme and common.as_bool(get("tme.enabled", True), True):
        log("[%s] PILLAR 3b single-cell TME rings ...", "pillar3b")
        try:
            cells = pd.read_csv(cells_path)
            cells = cells[cells["roi_id"].notna()].copy()
            cells["clone_id"] = cells["metacell_id"].map(clone_of_mc)
            cells["layer"] = cells["clone_id"].map(clone_layer)
            cells["is_epi"] = cells["is_observation"].map(common.as_bool)
            cells["nearest_epi_clone"] = ""
            cells["nearest_epi_layer"] = ""
            cells["dist_to_nearest_epi"] = np.nan
            cells["ring"] = ""
            for roi, d in cells.groupby("roi_id", sort=True):
                epi_d = d[d["is_epi"] & d["clone_id"].notna()]
                if len(epi_d) == 0:
                    continue
                tree = cKDTree(epi_d[["x", "y"]].values)
                dist, idx = tree.query(d[["x", "y"]].values, k=1)
                ne_clone = epi_d["clone_id"].fillna("unassigned").values[idx]
                ne_layer = epi_d["layer"].fillna("unassigned").values[idx]
                cells.loc[d.index, "nearest_epi_clone"] = np.where(ne_clone == "", "unassigned", ne_clone)
                cells.loc[d.index, "nearest_epi_layer"] = np.where(ne_layer == "", "unassigned", ne_layer)
                cells.loc[d.index, "dist_to_nearest_epi"] = dist
                bounds = [0] + radii
                ring = np.full(len(d), "far", dtype=object)
                for lo, hi in zip(bounds[:-1], bounds[1:]):
                    ring[(dist > lo) & (dist <= hi)] = "%g-%g" % (lo, hi)
                ring[dist <= 0] = "0-%g" % radii[0]
                cells.loc[d.index, "ring"] = ring
            epi_mask = cells["is_epi"].values
            cells.loc[epi_mask, "nearest_epi_clone"] = cells.loc[epi_mask, "clone_id"].fillna("unassigned").values
            cells.loc[epi_mask, "nearest_epi_layer"] = cells.loc[epi_mask, "layer"].fillna("unassigned").values
            cells.loc[epi_mask, "dist_to_nearest_epi"] = 0.0
            cells.loc[epi_mask, "ring"] = "epithelial"
            sc_cols = [c for c in ["cell_name", "x", "y", "roi_id", "major_celltype", "subtype", "metacell_id",
                                   "clone_id", "layer", "is_epi", "nearest_epi_clone", "nearest_epi_layer",
                                   "dist_to_nearest_epi", "ring"] if c in cells.columns]
            cells[sc_cols].to_csv(os.path.join(val, "single_cell_clone_assignments.csv.gz"),
                                  index=False, compression="gzip")
            ring_labels = ["%g-%g" % (a, b) for a, b in zip([0] + radii[:-1], radii)]
            ne = cells[(~epi_mask) & cells["ring"].isin(ring_labels)
                       & (cells["nearest_epi_clone"] != "unassigned")].copy()
            sub = cells["subtype"].astype(str) if "subtype" in cells.columns else pd.Series([""] * len(cells))
            maj = cells["major_celltype"].astype(str)
            GROUPS = {
                "T_all": maj == "T cells", "CD8_Teff": sub.str.contains("Teff", case=False, na=False),
                "CD8_Tex": sub.str.contains("Tex", case=False, na=False), "Treg": sub.str.contains("Treg", case=False, na=False),
                "B_cells": maj == "B cells", "Myeloid_all": maj == "Myeloid cells",
                "SPP1_TAM": sub.str.contains("SPP1", case=False, na=False),
                "M2_TAM": sub.str.contains("M2", case=False, na=False),
                "Fibroblasts": maj == "Fibroblasts", "Endothelial": maj == "Endothelial cells",
            }
            if get("tme.group_definitions", {}):
                GROUPS = {name: maj.isin(labels) | sub.isin(labels)
                          for name, labels in get("tme.group_definitions").items()}
            for gname, gmask in GROUPS.items():
                ne[gname] = gmask.loc[ne.index].astype(int)
            group_cols = list(GROUPS.keys())
            clone_nepi = cells[epi_mask & cells["clone_id"].notna()].groupby("clone_id").size().to_dict()
            tme_rows = []
            if len(ne):
                agg = ne.groupby(["nearest_epi_clone", "ring"])[group_cols].sum()
                tot = ne.groupby(["nearest_epi_clone", "ring"]).size().rename("n_noniepi")
                for (clone, ring), r in agg.iterrows():
                    roi = clone.rsplit("_c", 1)[0]
                    ntot = int(tot.loc[(clone, ring)]); nep = clone_nepi.get(clone, 0)
                    row = dict(roi_id=roi, clone_id=clone, layer=clone_layer.get(clone, ""), ring=ring,
                               neighborhood_mode=neighborhood_mode, distance_unit="um",
                               spatial_unit=context["spatial_unit"], platform=context["platform"],
                               n_background_units=ntot, n_observation_units_clone=int(nep))
                    for gname in group_cols:
                        cc = int(r[gname]); row["n_%s" % gname] = cc
                        row["frac_%s" % gname] = cc / ntot if ntot else np.nan
                        row["dens_%s" % gname] = cc / nep if nep else np.nan
                    tme_rows.append(row)
            tme_rings = pd.DataFrame(tme_rows)
            tme_rings.to_csv(os.path.join(val, "trans_tme_clone_rings.csv"), index=False)
            # group tests vs intact within ring
            from statsmodels.stats.multitest import multipletests as _bh
            test_rows = []
            min_g = int(get("tme.min_cells_per_group", 3))
            if len(tme_rings):
                for L in LAYER_ORDER[:-1]:
                    for ring in ring_labels:
                        a = tme_rings[(tme_rings["layer"] == L) & (tme_rings["ring"] == ring)]
                        b = tme_rings[(tme_rings["layer"] == INTACT) & (tme_rings["ring"] == ring)]
                        if len(a) < min_g or len(b) < min_g:
                            continue
                        for gname in group_cols:
                            for metric in ["frac", "dens"]:
                                col = "%s_%s" % (metric, gname)
                                U, p, d, meds = cliffs_delta(a[col].values, b[col].values)
                                test_rows.append(dict(comparison="%s_vs_%s" % (L, INTACT), layer=L, ring=ring,
                                                      cell_group=gname, metric=metric, n1=len(a), n2=len(b),
                                                      median1=meds[0], median2=meds[1], mannwhitney_U=U,
                                                      p_value=p, cliffs_delta=d))
            tme_tests = pd.DataFrame(test_rows)
            if len(tme_tests):
                bh = np.full(len(tme_tests), np.nan)
                for _, pos in tme_tests.groupby(["comparison", "ring"]).indices.items():
                    pv = tme_tests.iloc[list(pos)]["p_value"].values; fin = np.isfinite(pv)
                    if fin.sum():
                        bh[list(np.array(pos)[fin])] = _bh(pv[fin], method="fdr_bh")[1]
                tme_tests["bh_fdr"] = bh
            tme_tests.to_csv(os.path.join(val, "trans_tme_group_tests.csv"), index=False)
            log("  TME rings rows=%d tests=%d", len(tme_rings), len(tme_tests))
        except Exception as e:
            log("  TME analysis skipped: %s", e)

    # Intrinsic expression scoring does not depend on running physical rings.
    if cells is None and os.path.exists(cells_path):
        cells = pd.read_csv(cells_path)
        cells["clone_id"] = cells["metacell_id"].map(clone_of_mc)
        epi_mask = cells["is_observation"].map(common.as_bool).values

    # ------------------------------------------------------------------ PILLAR 3c: intrinsic
    intrinsic_scores = None
    if args.h5ad and os.path.exists(args.h5ad):
        log("[%s] PILLAR 3c intrinsic pathway scores ...", "pillar3c")
        try:
            intrinsic_scores = intrinsic_pathways(args.h5ad, cells, epi_mask, clone_layer, log)
            if intrinsic_scores is not None:
                intrinsic_scores.to_csv(os.path.join(val, "intrinsic_clone_scores.csv"), index=False)
                ip_rows = []
                pnames = [c for c in intrinsic_scores.columns if c.endswith("_score")]
                for L in LAYER_ORDER[:-1]:
                    a = intrinsic_scores[intrinsic_scores["layer"] == L]
                    b = intrinsic_scores[intrinsic_scores["layer"] == INTACT]
                    if len(a) < 2 or len(b) < 2:
                        continue
                    for pname in pnames:
                        U, p, d, meds = cliffs_delta(a[pname].values, b[pname].values)
                        ip_rows.append(dict(comparison="%s_vs_%s" % (L, INTACT), layer=L, pathway=pname,
                                            n1=len(a), n2=len(b), median1=meds[0], median2=meds[1],
                                            mannwhitney_U=U, p_value=p, cliffs_delta=d))
                pd.DataFrame(ip_rows).to_csv(os.path.join(val, "intrinsic_pathway_tests.csv"), index=False)
        except Exception as e:
            log("  intrinsic skipped: %s", e)

    # ------------------------------------------------------------------ PILLAR 3d: heterogeneity
    log("[%s] PILLAR 3d within-ROI heterogeneity ...", "pillar3d")
    het_rows = []
    LOSS_LAYERS = pc.LOSS_LAYERS
    het_cores = roi_sum.loc[roi_sum["has_both_loss_and_intact"], "roi_id"].tolist() if len(roi_sum) else []
    clone_metrics = ["%s_ols_resid_z" % G_MTAP, "%s_cp10k" % G_MTAP,
                     "chr9p21_cnv_pre", "delta_9p21_minus_9q", "hmm_9p21_loss_frac"]
    for roi in het_cores:
        d = clones[clones["roi_id"] == roi]
        loss = d[d["layer"].isin(LOSS_LAYERS)].sort_values("n_cells", ascending=False)
        intc = d[d["layer"] == INTACT].sort_values("n_cells", ascending=False)
        if len(loss) == 0 or len(intc) == 0:
            continue
        lc, ic = loss["clone_id"].iloc[0], intc["clone_id"].iloc[0]
        for m in clone_metrics:
            if m not in clones.columns:
                continue
            lv, iv = clones.loc[clones["clone_id"] == lc, m].iloc[0], clones.loc[clones["clone_id"] == ic, m].iloc[0]
            het_rows.append(dict(level="clone", roi_id=roi, loss_id=lc, intact_id=ic, metric=m,
                                 loss_value=lv, intact_value=iv,
                                 delta=(lv - iv) if (np.isfinite(lv) and np.isfinite(iv)) else np.nan,
                                 n_loss=int(loss["n_cells"].iloc[0]), n_intact=int(intc["n_cells"].iloc[0]),
                                 mwu_p=np.nan))
    # metacell-level
    mc_metrics = [c for c in ["%s_cp10k" % G_MTAP, "%s_cp10k" % G_C2A, "chr9p21_cnv_pre",
                              "delta_9p21_minus_9q", "hmm_9p21_loss_frac"] if c in epi.columns]
    for roi, d in epi.groupby("roi_id", sort=True):
        xm = d["mc_dna_loss"].values
        im = d["cnv_no_loss_detected"].values
        nl, ni = int(xm.sum()), int(im.sum())
        if nl < 5 or ni < 5:
            continue
        for m in mc_metrics:
            x = d.loc[xm, m].values; y = d.loc[im, m].values
            x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
            p = mannwhitneyu(x, y, alternative="two-sided")[1] if (len(x) >= 2 and len(y) >= 2) else np.nan
            het_rows.append(dict(level="metacell", roi_id=roi, loss_id="dna_loss_mc", intact_id="dna_intact_mc",
                                 metric=m, loss_value=float(np.median(x)) if len(x) else np.nan,
                                 intact_value=float(np.median(y)) if len(y) else np.nan,
                                 delta=(float(np.median(x)) - float(np.median(y))) if (len(x) and len(y)) else np.nan,
                                 n_loss=nl, n_intact=ni, mwu_p=p))
    het = pd.DataFrame(het_rows)
    if len(het):
        summ = []
        for (lvl, m), sub in het.groupby(["level", "metric"]):
            dd = sub["delta"].dropna().values
            if len(dd) < 3:
                continue
            try:
                wstat, wp = wilcoxon(dd)
            except Exception:
                wstat, wp = np.nan, np.nan
            summ.append(dict(level=lvl, roi_id="__PAIRED_WILCOXON__", loss_id="", intact_id="", metric=m,
                             loss_value=np.nan, intact_value=np.nan, delta=float(np.median(dd)),
                             n_loss=np.nan, n_intact=np.nan, mwu_p=np.nan, n_pairs=len(dd),
                             wilcoxon_stat=wstat, wilcoxon_p=wp, n_positive=int((dd > 0).sum())))
        for col in ["n_pairs", "wilcoxon_stat", "wilcoxon_p", "n_positive"]:
            het[col] = np.nan
        if summ:
            het = pd.concat([het, pd.DataFrame(summ)], ignore_index=True)
    het.to_csv(os.path.join(val, "within_roi_heterogeneous_tests.csv"), index=False)

    # ------------------------------------------------------------------ summary
    log("DONE. clones=%d ROIs=%d ; layers: %s", len(clones), clones["roi_id"].nunique(),
        clones["layer"].value_counts().to_dict())
    log.close()


def intrinsic_pathways(h5ad, cells, epi_mask, clone_layer, log):
    """Compute clone-level tumour-intrinsic pathway scores from a h5ad (epi cells)."""
    import h5py
    import scipy.sparse as sp
    PATHWAYS = {
        "IFN_ISG": ["STAT1", "MX1", "IFIT1", "IFIT2", "IFIT3", "OAS1", "OAS3", "IFITM1", "ISG15"],
        "IFN_chemokine": ["CXCL9", "CXCL10", "CXCL11"],
        "MHC_I_antigen": ["TAP1", "TAP2", "CD274", "B2M", "HLA-A", "HLA-B", "HLA-C"],
        "Proliferation": ["MKI67"],
        "Hypoxia_glycolysis": ["VEGFA", "LDHA"],
    }
    if cells is None:
        return None
    epi_cells = cells[epi_mask & cells["clone_id"].notna()].copy()
    if len(epi_cells) == 0:
        return None
    # map cell names -> h5ad obs rows
    with h5py.File(h5ad, "r") as f:
        var_names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["var/_index"][:]]
        col_of = {g: i for i, g in enumerate(var_names)}
        targ = sorted({g for gl in PATHWAYS.values() for g in gl if g in col_of})
        if not targ:
            return None
        tcol = np.array([col_of[g] for g in targ], dtype=np.int64)
        obs_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["obs/_index"][:]]
        pos = {o: i for i, o in enumerate(obs_ids)}
        indptr = f["X/indptr"][:]
        # gather counts for target genes via chunked CSR scan
        rows = np.array([pos.get(str(c), -1) for c in epi_cells["cell_name"].values])
        keep = rows >= 0
        rows = rows[keep]
        cells_e = epi_cells.iloc[np.where(keep)[0]]
        if len(rows) == 0:
            return None
        order = np.argsort(rows)
        rows = rows[order]; cells_e = cells_e.iloc[order]
        cnt = np.zeros((len(rows), len(targ)))
        tot = np.zeros(len(rows))
        lookup = np.full(len(var_names), -1, dtype=np.int64)
        lookup[tcol] = np.arange(len(targ))
        data, indices = f["X/data"], f["X/indices"]
        for i, r in enumerate(rows):
            a, b = indptr[r], indptr[r + 1]
            cols = indices[a:b]; dat = data[a:b].astype(float)
            tot[i] = dat.sum()
            comp = lookup[cols]; sel = comp >= 0
            if sel.any():
                np.add.at(cnt[i], comp[sel], dat[sel])
        with np.errstate(divide="ignore", invalid="ignore"):
            cp10k = np.where(tot[:, None] > 0, 1e4 * cnt / tot[:, None], 0.0)
    gene_cp = pd.DataFrame(cp10k, columns=targ)
    gene_cp["clone_id"] = cells_e["clone_id"].values
    clone_expr = gene_cp.groupby("clone_id").mean(numeric_only=True)
    z = (clone_expr - clone_expr.mean()) / clone_expr.std(ddof=0).replace(0, np.nan)
    out = pd.DataFrame(index=clone_expr.index)
    for pname, gl in PATHWAYS.items():
        present = [g for g in gl if g in z.columns]
        out["%s_score" % pname] = z[present].mean(axis=1) if present else np.nan
    out = out.reset_index()
    out["layer"] = out["clone_id"].map(clone_layer)
    out["roi_id"] = out["clone_id"].str.rsplit("_c", n=1).str[0]
    return out


if __name__ == "__main__":
    main()
