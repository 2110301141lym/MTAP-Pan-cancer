#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 1 -- build SpatialInferCNV inputs from a spatial transcriptomics h5ad.

Generic, configuration-driven preprocessing that works for Xenium and Visium
(and any AnnData with an (x, y) coordinate embedding). It turns cells/spots into
"units" (spatial metacells or individual spots), assigns them to one observation
group per ROI plus diploid reference groups, and emits the standard inferCNV
folder layout.

Usage
-----
python scripts/01_prepare_inputs.py \
    --sample-id sampleA --h5ad sampleA.h5ad --config configs/default_config.yaml \
    --out-dir results/sampleA/inputs --tmp-dir tmp \
    [--celltype-csv sampleA_celltypes.csv] [--fov-csv sampleA_fov.csv] \
    [--platform xenium|visium] [--spatial-unit metacell|spot] [--counts-layer counts]

Outputs (in --out-dir)
----------------------
counts.mtx, genes.tsv, barcodes.tsv, annotations.txt, ref_groups.txt,
gene_order_autosomes.tsv, metacell_metadata.csv, cell_to_metacell.csv.gz,
roi_summary_qc.csv
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import pan_cancer as pc  # noqa: E402


# =========================================================================== helpers
def rnd_div(n, target):
    """Round(n / target) with half-up rounding and a floor of 1."""
    return max(1, int(np.floor(n / float(target) + 0.5)))


def load_celltype_table(path):
    """Return (obs_id -> (major_type, subtype), obs_id -> spot_class) from an external CSV.

    The second dict is populated only when the CSV carries a spot-class column
    (e.g. an RCTD ``spot_class`` output); otherwise it is empty.
    """
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}

    id_choices = ["cell_id", "barcode", "obs_name", "cell", "cellname", "id", "index"]
    id_col = next((cols[c] for c in id_choices if c in cols), None)
    if id_col is None:
        id_col = df.columns[0]

    type_choices = ["major_celltype", "celltype_major", "celltype", "cell_type",
                    "first_type", "type", "label"]
    type_col = next((cols[c] for c in type_choices if c in cols), None)
    if type_col is None:
        remaining = [c for c in df.columns if c != id_col]
        if not remaining:
            raise ValueError("celltype CSV has no cell-type column: %s" % path)
        type_col = remaining[0]

    sub_choices = ["subtype", "cell_subtype", "fine_type", "first_type"]
    sub_col = next((cols[c] for c in sub_choices if c in cols and c != type_col.lower()), None)

    spot_choices = ["spot_class", "spotclass", "spot_class_rctd", "rctd_class", "spot_type"]
    spot_col = next((cols[c] for c in spot_choices if c in cols), None)

    out = {}
    spot_out = {}
    ids = df[id_col].astype(str).values
    types = df[type_col].astype(str).values
    subs = df[sub_col].astype(str).values if sub_col is not None else [""] * len(df)
    spots = df[spot_col].astype(str).values if spot_col is not None else None
    for i, cid in enumerate(ids):
        out[cid] = (types[i], subs[i])
        if spots is not None:
            spot_out[cid] = spots[i]
    return out, spot_out


def load_fov_polygons(path):
    """Parse ROI polygons. Supports the reference 3-line format and named columns.

    Returns (roi_names_in_order, {roi -> Nx2 array}).
    """
    from matplotlib.path import Path  # noqa: F401  (imported for containment)
    with open(path, "r") as fh:
        first = fh.readline()
    ref_style = (":" in first) and ("\t" not in first) and ("," in first)
    if ref_style:
        names = [x.strip() for x in first.split(":", 1)[1].split(",") if x.strip()]
        poly = pd.read_csv(path, skiprows=3, header=None, names=["sel", "x", "y"])
        poly["sel"] = poly["sel"].astype(str).str.strip()
        roi_order = names
    else:
        poly = pd.read_csv(path)
        cols = {c.lower().strip(): c for c in poly.columns}
        roi_key = next((cols[c] for c in ["sel", "roi", "roi_id", "core_id", "core",
                                          "sample", "fov", "region"] if c in cols), None)
        if roi_key is None or "x" not in cols or "y" not in cols:
            raise ValueError("Unrecognised FOV polygon CSV: %s" % path)
        poly = poly.rename(columns={roi_key: "sel", cols["x"]: "x", cols["y"]: "y"})
        poly["sel"] = poly["sel"].astype(str).str.strip()
        roi_order = list(dict.fromkeys(poly["sel"].tolist()))

    polys = {}
    for roi in roi_order:
        vv = poly.loc[poly["sel"] == roi, ["x", "y"]].values.astype(float)
        if len(vv) >= 3:
            polys[roi] = np.vstack([vv, vv[0]])
    return [r for r in roi_order if r in polys], polys


def assign_roi_by_polygon(xy, roi_names, polys):
    from matplotlib.path import Path
    roi_of = np.array([None] * len(xy), dtype=object)
    for roi in roi_names:
        path = Path(polys[roi], closed=True)
        inside = path.contains_points(xy)
        take = (roi_of == None) & inside  # noqa: E711
        roi_of[take] = roi
    return roi_of


def subtype_category(label, explicit_map):
    """Map a fine subtype to invasive/prolif/diff/basal (or '')."""
    s = str(label).strip()
    if s in explicit_map:
        return explicit_map[s]
    low = s.lower()
    if "invas" in low:
        return "invasive"
    if "prolif" in low:
        return "prolif"
    if "differ" in low:
        return "diff"
    if "basal" in low:
        return "basal"
    return ""


def iter_matrix_chunks(adata, counts_layer, n_obs, chunk=50000):
    """Yield (start, end, csr_block) from adata.X or a layer (dense or sparse)."""
    source = adata.X if not counts_layer else adata.layers[counts_layer]
    for s in range(0, n_obs, chunk):
        e = min(n_obs, s + chunk)
        blk = source[s:e]
        if not sp.issparse(blk):
            blk = sp.csr_matrix(blk)
        else:
            blk = blk.tocsr()
        yield s, e, blk


# =========================================================================== main
def main():
    ap = argparse.ArgumentParser(description="Stage 1: build SpatialInferCNV inputs")
    ap.add_argument("--sample-id", required=True)
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--celltype-csv", default=None)
    ap.add_argument("--fov-csv", default=None)
    ap.add_argument("--platform", default="xenium", choices=["xenium", "visium"])
    ap.add_argument("--spatial-unit", default=None, choices=["metacell", "spot"])
    ap.add_argument("--counts-layer", default=None)
    args = ap.parse_args()

    tmp_dir = common.resolve_tmp_dir(args.tmp_dir)
    out_dir = common.ensure_dir(args.out_dir)
    log = common.Logger(args.sample_id, os.path.join(tmp_dir, "logs", "%s_stage1.log" % args.sample_id))

    default_cfg = Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml"
    cfg = common.load_config_with_defaults(args.config, default_cfg)
    get = lambda k, d=None: common.cfg_get(cfg, k, d)  # noqa: E731

    spatial_unit = args.spatial_unit or get("spatial.spatial_unit", "metacell")
    counts_layer = args.counts_layer or None
    ref_group_map = {k: v for k, v in get("celltype.ref_group_map", {}).items() if v}

    log("=== Stage 1: prepare inputs for %s (platform=%s, unit=%s) ===",
        args.sample_id, args.platform, spatial_unit)

    # ---------------------------------------------------------------- gene order
    var_names, var_ids = None, None
    gene_order_path = get("gene_order_path")
    gtf_path = get("gtf_path")
    if not gene_order_path and not gtf_path:
        raise SystemExit("Provide gene_order_path or gtf_path in the config.")

    import anndata as ad
    adata = ad.read_h5ad(args.h5ad, backed="r")
    var_names = np.asarray([str(x) for x in adata.var_names])
    if "gene_ids" in adata.var:
        var_ids = np.asarray([str(x).split(".")[0] for x in adata.var["gene_ids"]])
    else:
        var_ids = np.asarray([""] * len(var_names))
    n_obs, n_var = adata.n_obs, adata.n_vars
    log("h5ad: %d cells x %d genes", n_obs, n_var)

    gtf_df = None
    if gene_order_path:
        go = common.read_gene_order(gene_order_path)
        go["chr_num"] = go["chr"].map(common.CHR_ORDER)
        go = go[go["chr_num"].notna()].copy()
        go = go.sort_values(["chr_num", "start"], kind="stable").reset_index(drop=True)
        go = go.drop_duplicates("gene", keep="first").reset_index(drop=True)
        id_to_symbol = {}
    else:
        cache = os.path.join(tmp_dir, get("gtf_cache_name", "gene_order_autosomes.cache.tsv"))
        gtf_df = common.parse_gtf_genes(gtf_path, cache)
        gtf_df["chr_num"] = gtf_df["chrom"].map(common.CHR_ORDER)
        gtf_df = gtf_df[gtf_df["chr_num"].notna() & (gtf_df["gene_name"] != "")]
        gtf_df = gtf_df.drop_duplicates("gene_name", keep="first")
        id_to_symbol = dict(zip(gtf_df["gene_id"].astype(str), gtf_df["gene_name"].astype(str)))
        # gene order = panel genes that have autosomal coordinates, sorted
        panel_syms = set(var_names)
        sub = gtf_df[gtf_df["gene_name"].isin(panel_syms)].copy()
        sub = sub.sort_values(["chr_num", "start"], kind="stable")
        go = pd.DataFrame({"gene": sub["gene_name"].values, "chr": sub["chrom"].values,
                           "start": sub["start"].values, "end": sub["end"].values,
                           "chr_num": sub["chr_num"].values}).reset_index(drop=True)

    # map h5ad var columns -> gene order rows (symbol first, then gene_id->symbol)
    row_of_symbol = {g: i for i, g in enumerate(go["gene"].tolist())}
    grow_of_var = np.full(n_var, -1, dtype=np.int64)
    for i, g in enumerate(var_names):
        grown = row_of_symbol.get(g, -1)
        if grown < 0 and var_ids[i]:
            grown = row_of_symbol.get(id_to_symbol.get(var_ids[i], ""), -1)
        grow_of_var[i] = grown

    # keep only gene order rows that are actually present in the panel
    present_rows = np.unique(grow_of_var[grow_of_var >= 0])
    if len(present_rows) == 0:
        raise SystemExit("No gene-order genes matched the h5ad panel.")
    remap = np.full(len(go), -1, dtype=np.int64)
    remap[present_rows] = np.arange(len(present_rows))
    grow_of_var = np.where(grow_of_var >= 0, remap[np.clip(grow_of_var, 0, len(go) - 1)], -1)
    go = go.iloc[present_rows].reset_index(drop=True)
    NGENE = len(go)
    gene_symbols = go["gene"].tolist()
    gene_chr = go["chr"].tolist()
    gene_start = go["start"].values.astype(np.int64)
    gene_end = go["end"].values.astype(np.int64)
    log("gene order: %d autosomal genes retained from panel (no hard-coded count)", NGENE)

    # ---------------------------------------------------------------- molecules to export
    target_core = get("target.core_genes", []) or []
    decontam_markers = get("decontam.markers", []) or []
    meta_genes = list(dict.fromkeys((get("metadata_genes", []) or []) + target_core + decontam_markers
                                    + get("regression.purity_markers", [])))
    sym_to_var = {g: i for i, g in enumerate(var_names)}
    meta_present = [g for g in meta_genes if g in sym_to_var]
    meta_var_cols = np.array([sym_to_var[g] for g in meta_present], dtype=np.int64)
    log("per-metacell exported genes: %s", ",".join(meta_present))

    # ---------------------------------------------------------------- obs fields
    obs = adata.obs
    obs_index = np.asarray([str(x) for x in adata.obs_names])
    observation_mask, ref_selected, selection_audit = pc.select_obs_labels(obs, cfg)

    def obs_col(name):
        return np.asarray(obs[name].astype(str)) if name and name in obs.columns else None

    # coordinates
    coords_key = get("spatial.coords_key", "spatial")
    x_col, y_col = get("obs.x_col"), get("obs.y_col")
    if x_col and y_col and x_col in obs.columns and y_col in obs.columns:
        xy = np.column_stack([obs[x_col].astype(float), obs[y_col].astype(float)])
    elif coords_key in adata.obsm:
        xy = np.asarray(adata.obsm[coords_key])[:, :2].astype(float)
    else:
        raise SystemExit("No coordinates found (set obs.x_col/y_col or obsm['%s'])." % coords_key)

    # cell types
    celltype_col = get("obs.celltype_col")
    subtype_col = get("obs.subtype_col")
    if celltype_col and celltype_col not in obs and not args.celltype_csv:
        raise ValueError("Configured cell-type column is missing: %s" % celltype_col)
    csv_spot_class = None
    if args.celltype_csv:
        table, csv_spot = load_celltype_table(args.celltype_csv)
        # pick the best obs id to match against
        candidates = {"obs_names": obs_index}
        cid_col = get("obs.cell_id_col")
        if cid_col and cid_col in obs.columns:
            candidates[cid_col] = np.asarray(obs[cid_col].astype(str))
        elif "cell_id" in obs.columns:
            candidates["cell_id"] = np.asarray(obs["cell_id"].astype(str))
        best_key, best_hits = None, -1
        for k, arr in candidates.items():
            hits = sum(1 for a in arr if a in table)
            if hits > best_hits:
                best_key, best_hits = k, hits
        if best_hits <= 0:
            raise SystemExit("None of the celltype CSV ids matched the h5ad.")
        arr = candidates[best_key]
        raw_type = np.array([table.get(a, ("", ""))[0] for a in arr], dtype=object)
        raw_sub = np.array([table.get(a, ("", ""))[1] for a in arr], dtype=object)
        if csv_spot:
            csv_spot_class = np.array([csv_spot.get(a, "") for a in arr], dtype=object)
        log("cell types from CSV via '%s': %d/%d cells matched", best_key, best_hits, n_obs)
        if csv_spot_class is not None:
            log("spot_class column found in celltype CSV (%d non-empty)", int((csv_spot_class != "").sum()))
    elif celltype_col and celltype_col in obs.columns:
        raw_type = np.asarray(obs[celltype_col].astype(str))
        raw_sub = np.asarray(obs[subtype_col].astype(str)) if (subtype_col and subtype_col in obs.columns) else np.array([""] * n_obs, dtype=object)
        log("cell types from obs['%s']", celltype_col)
    else:
        # Role selection works without any cell-type annotation.
        raw_type = np.select([observation_mask, ref_selected], ["Observation", "Reference"], default="Unspecified")
        raw_sub = np.array([""] * n_obs, dtype=object)
        log("No cell types supplied; using explicit obs selection roles as aggregation labels")

    type_map = get("celltype.type_map", {}) or {}
    major = np.array([type_map.get(t, t) for t in raw_type], dtype=object)
    is_normal = pc.normal_annotations(obs, major, cfg)
    for label in dict.fromkeys(major[ref_selected]):
        ref_group_map.setdefault(label, "Ref_" + re.sub(r"\W+", "_", str(label)))
    default_fraction = 1.0 if spatial_unit != "spot" else np.nan
    tumor_fraction = pc.read_fraction(obs, get("obs.tumor_fraction_col"), default_fraction)
    tumor_rna_fraction = pc.read_fraction(obs, get("obs.tumor_rna_fraction_col"), default_fraction)
    diff_col = get("regression.differentiation_col")
    if diff_col and diff_col not in obs:
        raise ValueError("Configured differentiation covariate is missing: %s" % diff_col)
    differentiation = (pd.to_numeric(obs[diff_col], errors="raise").to_numpy(dtype=float)
                       if diff_col else np.full(n_obs, np.nan))

    # ROI assignment
    roi_col = get("obs.roi_col")
    if roi_col and roi_col not in obs and not args.fov_csv:
        raise ValueError("Configured ROI column is missing: %s" % roi_col)
    if args.fov_csv:
        roi_names, polys = load_fov_polygons(args.fov_csv)
        roi_of = assign_roi_by_polygon(xy, roi_names, polys)
        roi_order = roi_names
        log("ROI from FOV polygons: %d ROIs, %d cells inside", len(roi_names),
            int(sum(x is not None for x in roi_of)))
    elif roi_col and roi_col in obs.columns:
        roi_of = np.asarray(obs[roi_col].astype(str), dtype=object)
        roi_order = list(dict.fromkeys(roi_of.tolist()))
        log("ROI from obs['%s']: %d ROIs", roi_col, len(roi_order))
    else:
        roi_of = np.array([args.sample_id] * n_obs, dtype=object)
        roi_order = [args.sample_id]
        log("Single section treated as one ROI.")

    # Polygon vertices and input coordinates share the original coordinate units.
    # Convert only after ROI assignment, before exporting coordinates/distances.
    xy, context = pc.spatial_context(xy, cfg, args.platform, spatial_unit)
    context.update(sample_id=args.sample_id, counts_layer=counts_layer, schema_version=2,
                   selection=get("selection"), reference_strategy="user_supplied_obs_labels")

    # ---------------------------------------------------------------- per-cell stats
    total_col = get("obs.total_counts_col")
    tot = None
    if total_col and total_col in obs.columns:
        tot = obs[total_col].astype(float).values
    ngenes = np.zeros(n_obs, dtype=np.int64)
    percell_meta = np.zeros((n_obs, len(meta_present)), dtype=np.float64)
    percell_total_calc = np.zeros(n_obs, dtype=np.float64)

    log("scanning count matrix (chunked) ...")
    for s, e, blk in iter_matrix_chunks(adata, counts_layer, n_obs):
        percell_total_calc[s:e] = np.asarray(blk.sum(axis=1)).ravel()
        ngenes[s:e] = blk.getnnz(axis=1)
        if len(meta_var_cols):
            sub = blk[:, meta_var_cols]
            percell_meta[s:e] = np.asarray(sub.todense())
    if tot is None:
        tot = percell_total_calc
    log("per-cell totals: median %.0f, min %.0f", float(np.median(tot)), float(np.min(tot)))

    # ---------------------------------------------------------------- working set
    min_tc = int(get("metacell.min_tc", 100))
    roi_valid = np.array([r is not None for r in roi_of])
    working = roi_valid & (tot >= min_tc) & np.array([m != "" for m in major])
    log("working cells (in ROI & total>=%d): %d / %d", min_tc, int(working.sum()), n_obs)

    epi_target = float(get("metacell.epi_target", get("metacell.observation_target", 35)))
    ref_target = float(get("metacell.ref_target", 45))
    min_mc_cells = int(get("metacell.min_mc_cells", 10))
    min_mc_counts = float(get("metacell.min_mc_counts", 2000))
    min_epi_mc_per_roi = int(get("metacell.min_epi_mc_per_roi", get("metacell.min_observation_units_per_roi", 5)))
    ref_max_per_type = int(get("metacell.ref_max_per_type", 400))
    ref_downsample_to = int(get("metacell.ref_downsample_to", 350))
    obs_template = get("celltype.observation_group_template", "Tumor_{roi}")
    ref_order = get("celltype.ref_order", []) or []
    seed = int(get("seed", 1))

    # contamination filter for reference candidates
    decontam_max = int(get("decontam.max_counts", 1))
    marker_cols = [meta_present.index(m) for m in decontam_markers if m in meta_present]
    missing_markers = set(decontam_markers) - set(meta_present)
    if missing_markers:
        raise ValueError("Configured contamination markers absent from panel: %s" % sorted(missing_markers))
    ref_ok = np.ones(n_obs, dtype=bool)
    if marker_cols:
        for mc in marker_cols:
            ref_ok &= percell_meta[:, mc] <= decontam_max
        log("decontamination: %s <= %d", ",".join(decontam_markers), decontam_max)
    else:
        log("decontamination filter skipped (no markers present).")

    # ---------------------------------------------------------------- build units
    from sklearn.cluster import KMeans
    units = []  # dict(members(np.int64 array), group, is_ref, roi, major)

    def spatial_cluster(idx, target):
        pts = xy[idx]
        nk = rnd_div(len(idx), target)
        nk = min(nk, len(idx), max(1, len(np.unique(pts, axis=0))))
        if nk <= 1:
            return np.zeros(len(idx), dtype=np.int64)
        km = KMeans(n_clusters=nk, random_state=seed, n_init=10)
        return km.fit_predict(pts)

    if spatial_unit == "metacell":
        obs_idx_all = np.where(working & observation_mask)[0]
        for roi in roi_order:
            sel = obs_idx_all[roi_of[obs_idx_all] == roi]
            if len(sel) == 0:
                continue
            valid = []
            # Do not aggregate different candidate lineages or known normals.
            strata = dict.fromkeys((major[i], bool(is_normal[i])) for i in sel)
            for mtype, normal in strata:
                subset = sel[(major[sel] == mtype) & (is_normal[sel] == normal)]
                lab = spatial_cluster(subset, epi_target)
                for k in np.unique(lab):
                    mem = subset[lab == k]
                    if len(mem) >= min_mc_cells and tot[mem].sum() >= min_mc_counts:
                        valid.append(mem)
            if len(valid) < min_epi_mc_per_roi:
                log("  ROI %s excluded from observations (%d valid metacells < %d)",
                    roi, len(valid), min_epi_mc_per_roi)
                continue
            grp = obs_template.format(roi=roi)
            for mem in valid:
                units.append(dict(members=mem.astype(np.int64), group=grp, is_ref=False,
                                  roi=roi, major=observation_major(major, mem)))

        ref_idx_all = np.where(working & ref_selected & ref_ok)[0]
        ref_tmp = []
        for roi in roi_order:
            sel_roi = ref_idx_all[roi_of[ref_idx_all] == roi]
            if len(sel_roi) == 0:
                continue
            for mtype in dict.fromkeys([major[i] for i in sel_roi]):
                sel = sel_roi[np.array([major[i] == mtype for i in sel_roi])]
                lab = spatial_cluster(sel, ref_target)
                grp = ref_group_map[mtype]
                for k in np.unique(lab):
                    mem = sel[lab == k]
                    if len(mem) < min_mc_cells or tot[mem].sum() < min_mc_counts:
                        continue
                    ref_tmp.append(dict(members=mem.astype(np.int64), group=grp, is_ref=True,
                                        roi=roi, major=mtype, depth=float(tot[mem].sum())))
        units.extend(downsample_refs(ref_tmp, ref_order, ref_max_per_type, ref_downsample_to, log))
    else:  # spot mode: one unit per working cell
        obs_idx_all = np.where(working & observation_mask)[0]
        roi_obs_counts = pd.Series([roi_of[i] for i in obs_idx_all]).value_counts()
        valid_rois = {r for r, c in roi_obs_counts.items() if c >= min_epi_mc_per_roi}
        for roi in roi_order:
            n_obs_roi = int(roi_obs_counts.get(roi, 0))
            if 0 < n_obs_roi < min_epi_mc_per_roi:
                log("  ROI %s excluded from observations (%d valid spots < %d)",
                    roi, n_obs_roi, min_epi_mc_per_roi)
        for i in np.where(working)[0]:
            mt = major[i]
            if observation_mask[i]:
                if roi_of[i] not in valid_rois:
                    continue
                units.append(dict(members=np.array([i], dtype=np.int64),
                                  group=obs_template.format(roi=roi_of[i]),
                                  is_ref=False, roi=roi_of[i], major=mt))
            elif ref_selected[i] and ref_ok[i]:
                units.append(dict(members=np.array([i], dtype=np.int64),
                                  group=ref_group_map[mt], is_ref=True, roi=roi_of[i],
                                  major=mt, depth=float(tot[i])))
        obs_units = [u for u in units if not u["is_ref"]]
        ref_units = [u for u in units if u["is_ref"]]
        ref_units = downsample_refs(ref_units, ref_order, ref_max_per_type, ref_downsample_to, log)
        units = obs_units + ref_units

    if not units:
        raise SystemExit("No units were built; check cell types / ROI / filters.")

    # ---------------------------------------------------------------- order & ids
    obs_units = [u for u in units if not u["is_ref"]]
    ref_units = [u for u in units if u["is_ref"]]
    if not obs_units or not ref_units:
        raise ValueError("Both explicit observation and diploid reference units are required after QC")
    ref_units.sort(key=lambda u: (ref_order.index(u["group"]) if u["group"] in ref_order else 999,
                                  roi_order.index(u["roi"]) if u["roi"] in roi_order else 999))
    ordered = obs_units + ref_units
    NMC = len(ordered)

    used = {}
    for col, u in enumerate(ordered):
        g = u["group"]
        k = used.get(g, 0)
        used[g] = k + 1
        u["mc_id"] = "%s_mc%03d" % (g, k)
        u["col"] = col
    log("units: %d observation + %d reference = %d", len(obs_units), len(ref_units), NMC)

    mc_of_cell = np.full(n_obs, -1, dtype=np.int64)
    for u in ordered:
        mc_of_cell[u["members"]] = u["col"]

    # ---------------------------------------------------------------- count matrix
    log("accumulating %d x %d count matrix ...", NGENE, NMC)
    acc = np.zeros((NGENE, NMC), dtype=np.float64)
    out_lin_cap = NGENE * NMC
    for s, e, blk in iter_matrix_chunks(adata, counts_layer, n_obs):
        coo = blk.tocoo()
        grow = grow_of_var[coo.col]
        sel = grow >= 0
        if not sel.any():
            continue
        global_cell = coo.row + s
        mc = mc_of_cell[global_cell[sel]]
        keep = mc >= 0
        if not keep.any():
            continue
        lin = grow[sel][keep] * NMC + mc[keep]
        acc += np.bincount(lin, weights=coo.data[sel][keep],
                           minlength=out_lin_cap).reshape(NGENE, NMC)
    M = np.rint(acc).astype(np.int64)
    log("matrix nnz=%d, max=%d, density=%.2f%%", int((M > 0).sum()), int(M.max()),
        100.0 * (M > 0).sum() / max(1, M.size))

    # ---------------------------------------------------------------- metadata
    mc_total = M.sum(axis=0).astype(np.float64)
    mc_ncounts = (M > 0).sum(axis=0)
    subtype_map = get("celltype.subtype_category", {}) or {}
    cat = np.array([subtype_category(s, subtype_map) for s in raw_sub], dtype=object)
    spot_class_col = get("obs.spot_class_col")
    if spot_class_col and spot_class_col in obs.columns:
        spot_class = np.asarray(obs[spot_class_col].astype(str))
    elif csv_spot_class is not None:
        spot_class = csv_spot_class
    else:
        spot_class = None

    meta_rows = []
    for u in ordered:
        mem = u["members"]
        col = u["col"]
        n = len(mem)
        tt = mc_total[col]
        row = dict(
            metacell_id=u["mc_id"], group_name=u["group"], is_reference=bool(u["is_ref"]),
            roi_id=u["roi"], major_celltype=u["major"], n_cells=int(n),
            x_mean=float(xy[mem, 0].mean()), y_mean=float(xy[mem, 1].mean()),
            total_counts=float(tt), n_genes_detected=int(mc_ncounts[col]),
            mean_cell_counts=float(tt / n) if n else np.nan,
            frac_invasive=float((cat[mem] == "invasive").mean()),
            frac_prolif=float((cat[mem] == "prolif").mean()),
            frac_diff=float((cat[mem] == "diff").mean()),
            frac_basal=float((cat[mem] == "basal").mean()),
            frac_singlet=(float((spot_class[mem] == "singlet").mean())
                          if spot_class is not None else np.nan),
            platform=args.platform, spatial_unit=spatial_unit,
            normal_fraction=float(is_normal[mem].mean()),
            tumor_fraction=(float(tumor_fraction[mem].mean()) if np.isfinite(tumor_fraction[mem]).all() else np.nan),
            tumor_rna_fraction=(float(np.average(tumor_rna_fraction[mem], weights=percell_total_calc[mem]))
                                if np.isfinite(tumor_rna_fraction[mem]).all() and percell_total_calc[mem].sum() > 0 else np.nan),
            differentiation_score=(float(differentiation[mem].mean()) if np.isfinite(differentiation[mem]).all() else np.nan),
        )
        for j, g in enumerate(meta_present):
            c = float(percell_meta[mem, j].sum())
            row["%s_counts" % g] = c
            row["%s_cp10k" % g] = (1e4 * c / tt) if tt > 0 else 0.0
        meta_rows.append(row)
    meta_df = pd.DataFrame(meta_rows)

    # ---------------------------------------------------------------- write outputs
    log("writing outputs to %s", out_dir)
    with open(os.path.join(out_dir, "genes.tsv"), "w") as fh:
        fh.write("\n".join(gene_symbols) + "\n")
    with open(os.path.join(out_dir, "barcodes.tsv"), "w") as fh:
        fh.write("\n".join(u["mc_id"] for u in ordered) + "\n")
    pd.DataFrame({"gene": gene_symbols, "chr": gene_chr, "start": gene_start,
                  "end": gene_end}).to_csv(
        os.path.join(out_dir, "gene_order_autosomes.tsv"), sep="\t", header=False, index=False)
    with open(os.path.join(out_dir, "annotations.txt"), "w") as fh:
        for u in ordered:
            fh.write("%s\t%s\n" % (u["mc_id"], u["group"]))
    ref_units_order = list(dict.fromkeys(u["group"] for u in ref_units))
    present_set = set(ref_units_order)
    present_ref = [g for g in ref_order if g in present_set]
    present_ref += [g for g in ref_units_order if g not in ref_order]
    with open(os.path.join(out_dir, "ref_groups.txt"), "w") as fh:
        fh.write("\n".join(present_ref) + ("\n" if present_ref else ""))
    meta_df.to_csv(os.path.join(out_dir, "metacell_metadata.csv"), index=False)
    common.write_json(os.path.join(out_dir, "preparation_manifest.json"), context)
    selection_audit.update(n_observation_units=len(obs_units), n_reference_units=len(ref_units),
                           n_observation_cells_retained=sum(len(u["members"]) for u in obs_units),
                           n_reference_cells_retained=sum(len(u["members"]) for u in ref_units))
    common.write_json(os.path.join(out_dir, "selection_audit.json"), selection_audit)

    # counts.mtx (integer MatrixMarket)
    S = sp.csr_matrix(M.astype(np.int32))
    with open(os.path.join(out_dir, "counts.mtx"), "w") as fh:
        fh.write("%%MatrixMarket matrix coordinate integer general\n")
        fh.write("%% SpatialInferCNV units (autosomal genes x %s units)\n" % spatial_unit)
        fh.write("%d %d %d\n" % (NGENE, NMC, S.nnz))
        ip = S.indptr
        r0 = 0
        while r0 < NGENE:
            r1 = int(np.searchsorted(ip, ip[r0] + 1_000_000, side="right"))
            r1 = max(r0 + 1, min(r1, NGENE))
            a, b = ip[r0], ip[r1]
            if b > a:
                rows = np.repeat(np.arange(r0 + 1, r1 + 1, dtype=np.int64), np.diff(ip[r0:r1 + 1]))
                blk = np.column_stack([rows, S.indices[a:b].astype(np.int64) + 1,
                                       S.data[a:b].astype(np.int64)])
                np.savetxt(fh, blk, fmt="%d")
            r0 = r1

    # cell_to_metacell for all in-ROI cells (TME context)
    in_roi = np.where(roi_valid)[0]
    mc_name = np.array([""] * n_obs, dtype=object)
    for u in ordered:
        mc_name[u["members"]] = u["mc_id"]
    cell_df = pd.DataFrame({
        "cell_name": obs_index[in_roi],
        "x": xy[in_roi, 0], "y": xy[in_roi, 1],
        "roi_id": roi_of[in_roi],
        "major_celltype": major[in_roi],
        "subtype": raw_sub[in_roi],
        "spot_class": (spot_class[in_roi] if spot_class is not None else ""),
        "transcript_counts": tot[in_roi],
        "n_genes_by_counts": ngenes[in_roi],
        "metacell_id": mc_name[in_roi],
        "is_observation": observation_mask[in_roi],
        "is_reference_selected": ref_selected[in_roi],
        "is_annotated_normal": is_normal[in_roi],
        "tumor_fraction": tumor_fraction[in_roi],
        "tumor_rna_fraction": tumor_rna_fraction[in_roi],
    })
    for j, g in enumerate(meta_present):
        cell_df["%s_counts" % g] = percell_meta[in_roi, j]
    cell_df.to_csv(os.path.join(out_dir, "cell_to_metacell.csv.gz"), index=False, compression="gzip")

    # ROI QC
    qc_rows = []
    for roi in roi_order:
        sub = meta_df[meta_df["roi_id"] == roi]
        obs_m = sub[~sub["is_reference"].astype(bool)]
        ref_m = sub[sub["is_reference"].astype(bool)]
        in_roi_mask = roi_of == roi
        row = dict(
            roi_id=roi,
            total_cells=int((in_roi_mask & working).sum()),
            obs_cells=int((in_roi_mask & working & observation_mask).sum()),
            ref_cells=int((in_roi_mask & working & ref_selected).sum()),
            n_obs_metacells=int(len(obs_m)), n_ref_metacells=int(len(ref_m)),
            obs_med_genes_per_mc=float(obs_m["n_genes_detected"].median()) if len(obs_m) else np.nan,
            obs_MTAP_cp10k=_safe_mean(obs_m.get("MTAP_cp10k")),
            ref_MTAP_cp10k=_safe_mean(ref_m.get("MTAP_cp10k")),
            obs_CDKN2A_cp10k=_safe_mean(obs_m.get("CDKN2A_cp10k")),
            obs_CDKN2B_cp10k=_safe_mean(obs_m.get("CDKN2B_cp10k")),
            frac_diff_epi=float(np.average(obs_m["frac_diff"], weights=obs_m["n_cells"])) if len(obs_m) and obs_m["n_cells"].sum() else np.nan,
            included=bool(len(obs_m) > 0),
        )
        rr = row["obs_MTAP_cp10k"], row["ref_MTAP_cp10k"]
        row["obs_vs_ref_MTAP_ratio"] = (rr[0] / rr[1]) if (np.isfinite(rr[0]) and np.isfinite(rr[1]) and rr[1] > 0) else np.nan
        qc_rows.append(row)
    pd.DataFrame(qc_rows).to_csv(os.path.join(out_dir, "roi_summary_qc.csv"), index=False)

    # ---------------------------------------------------------------- summary
    log("DONE. genes=%d units=%d (obs=%d ref=%d) ROIs=%d",
        NGENE, NMC, len(obs_units), len(ref_units), len(roi_order))
    log("ref groups present: %s", ",".join(present_ref) if present_ref else "<none>")
    log.close()


def observation_major(major, mem):
    vals = pd.Series(major[mem]).value_counts()
    return vals.index[0] if len(vals) else ""


def _safe_mean(series):
    if series is None or len(series) == 0:
        return float("nan")
    v = pd.to_numeric(series, errors="coerce").values
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def downsample_refs(ref_list, ref_order, max_per_type, downsample_to, log):
    """Stratified (by ROI, high depth) downsample of reference units per group."""
    by_group = {}
    for r in ref_list:
        by_group.setdefault(r["group"], []).append(r)
    out = []
    group_order = list(ref_order) + [g for g in by_group if g not in ref_order]
    for grp in group_order:
        lst = by_group.get(grp, [])
        if not lst:
            continue
        if len(lst) <= max_per_type or downsample_to >= len(lst):
            out.extend(lst)
            continue
        df = pd.DataFrame([{"roi": r["roi"], "depth": r.get("depth", 0.0), "idx": i}
                           for i, r in enumerate(lst)])
        cnt = df.groupby("roi").size()
        quota_f = cnt / cnt.sum() * downsample_to
        quota = np.floor(quota_f).astype(int)
        rem = downsample_to - int(quota.sum())
        for c in (quota_f - quota).sort_values(ascending=False).index[:max(0, rem)]:
            quota[c] += 1
        chosen = []
        for roi, q in quota.items():
            sub = df[df["roi"] == roi].sort_values("depth", ascending=False)
            chosen.extend(sub["idx"].values[:int(q)].tolist())
        out.extend([lst[i] for i in chosen])
        log("  [downsample] %s: %d -> %d", grp, len(lst), len(chosen))
    return out


if __name__ == "__main__":
    main()
