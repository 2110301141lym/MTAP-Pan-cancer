#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 4 -- generic, no-hardcoded visualisations.

Produces, for a single sample:
  * a dual-evidence scatter (chr9p21 CNV vs MTAP ratio / residual z) coloured by
    the four-quadrant clone call;
  * a genome-wide denoised siCNV heatmap (only if infercnv.observations.txt and
    infercnv.references.txt are present), with chr9p21 landmarks annotated.

With --cohort-mode it instead aggregates every sample's clone calls below
``--cohort-dir`` into cohort figures.

All matplotlib/cache/temp paths are forced under --tmp-dir.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

LAYER_COLORS = {
    "9p21_MTAP_CoDel": "#B80F2A",
    "9p21_Loss_MTAP_Intact": "#F0783E",
    "MTAP_Low_NoCNV": "#F4A942",
    "9p21_MTAP_Intact": "#4E9BCD",
    "Unclassified": "#999999",
}


def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any():
            return c
    return None


def setup_mpl(tmp_dir, dpi):
    common.set_matplotlib_config(tmp_dir)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white", "figure.dpi": dpi})
    return plt


def scatter_sample(plt, clones, sample_id, out_png, cfg, get):
    if clones is None or len(clones) == 0 or "clone_id" not in clones.columns:
        return None
    xcol = pick_col(clones, ["chr9p21_cnv_call", "chr9p21_cnv_pre", "chr9p21_cnv_den", "chr9p_cnv_pre"])
    cfg_metric = get("plot.scatter_y_metric", "MTAP_ratio_vs_core_ref")
    ycol = pick_col(clones, [cfg_metric, "MTAP_ratio_vs_core_ref", "MTAP_ratio_vs_slide_ref",
                             "MTAP_ratio_vs_epi_med", "MTAP_ols_resid_z"])
    if xcol is None or ycol is None:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    layers = get("classification.layer_order", list(LAYER_COLORS.keys()))
    if "Unclassified" in clones["layer"].values and "Unclassified" not in layers:
        layers = list(layers) + ["Unclassified"]
    for L in layers:
        sub = clones[clones["layer"] == L]
        if len(sub) == 0:
            continue
        ax.scatter(pd.to_numeric(sub[xcol], errors="coerce"), pd.to_numeric(sub[ycol], errors="coerce"),
                   s=28 + 1.5 * np.sqrt(sub.get("n_cells", pd.Series([10] * len(sub))).values.astype(float)),
                   c=LAYER_COLORS.get(L, "#888888"), label="%s (n=%d)" % (L, len(sub)),
                   edgecolors="black", linewidths=0.3, alpha=0.85)
    cnv_thr = float(get("classification.cnv_thr", 0.93))
    ax.axvline(cnv_thr, color="grey", ls="--", lw=0.8)
    if "ratio" in ycol:
        mtap_thr = float(get("classification.mtap_ratio_thr", 0.35))
        ax.axhline(mtap_thr, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("chr9p21 CNV proxy (calling scale)" if xcol.endswith("_call") else xcol)
    ax.set_ylabel(ycol.replace("_", " "))
    ax.set_title("%s -- dual-evidence clone calls" % sample_id, fontsize=9, fontweight="bold")
    ax.legend(fontsize=6, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out_png, dpi=int(get("plot.dpi", 300)), bbox_inches="tight")
    plt.close(fig)
    return out_png


def read_matrix_ws(path):
    return pd.read_csv(path, sep=r"\s+", index_col=0)


def heatmap_sample(plt, samples_dirs, out_png, cfg, get, log):
    """Genome-wide denoised heatmap if observation/reference matrices exist."""
    run_dir = samples_dirs["infercnv"]
    obs_p = os.path.join(run_dir, "infercnv.observations.txt")
    ref_p = os.path.join(run_dir, "infercnv.references.txt")
    if not (os.path.exists(obs_p) and os.path.exists(ref_p)):
        log("  heatmap skipped (infercnv.observations.txt / references.txt not found)")
        return None
    go_p = os.path.join(samples_dirs["inputs"], "gene_order_autosomes.tsv")
    if not os.path.exists(go_p):
        log("  heatmap skipped (gene_order_autosomes.tsv not found)")
        return None
    go = common.read_gene_order(go_p)
    go["chr_num"] = go["chr"].map(common.CHR_ORDER)
    go = go[go["chr_num"].notna()].sort_values(["chr_num", "start"], kind="stable")
    gene_rank = {g: i for i, g in enumerate(go["gene"])}

    obs = read_matrix_ws(obs_p)
    ref = read_matrix_ws(ref_p)
    genes = [g for g in go["gene"] if g in obs.index and g in ref.index]
    if not genes:
        log("  heatmap skipped (no shared genes)")
        return None
    genes = sorted(genes, key=lambda g: gene_rank[g])
    go = go.set_index("gene").loc[genes]

    max_cells = int(get("plot.max_plot_cells_heatmap", 2000))

    def sample_cols(df, annotation_csv):
        cols = list(df.columns)
        if len(cols) > max_cells:
            rng = np.random.default_rng(int(get("seed", 1)))
            cols = sorted(rng.choice(cols, max_cells, replace=False).tolist())
        return cols

    ann_p = os.path.join(samples_dirs["clonal"], "all_metacells_clone_assignments.csv")
    ann = pd.read_csv(ann_p) if os.path.exists(ann_p) else None
    layer_of = dict(zip(ann["metacell_id"], ann["layer"])) if ann is not None else {}
    clone_of = dict(zip(ann["metacell_id"], ann["clone_id"])) if ann is not None else {}

    layer_order = get("classification.layer_order", list(LAYER_COLORS.keys()))
    ref_cols = sample_cols(ref, None)
    obs_cols = sample_cols(obs, None)
    # Order observed columns so heatmap rows form clean layer/clone blocks that
    # line up 1:1 with the class colour bar drawn on the right.
    if ann is not None and obs_cols:
        layer_rank = {L: i for i, L in enumerate(layer_order)}
        obs_cols = sorted(
            obs_cols,
            key=lambda c: (layer_rank.get(layer_of.get(c), len(layer_rank)),
                           str(clone_of.get(c, "")), str(c)))
    blocks = []
    for cols, mat, name in [(ref_cols, ref, "Ref"), (obs_cols, obs, "Obs")]:
        if not cols:
            continue
        sub = mat.loc[genes, cols].to_numpy().T   # (n_cols, n_genes)
        blocks.append((name, cols, sub))
    if not blocks:
        return None
    heat = np.concatenate([b[2] for b in blocks], axis=0)  # (n_rows, n_genes)
    col_labels = [(name, c) for name, cols, _ in blocks for c in cols]
    block_keys = [(("Ref",) if name == "Ref" else ("Obs", layer_of.get(c)))
                  for name, c in col_labels]

    vmin = float(get("plot.vmin", 0.85)); vmax = float(get("plot.vmax", 1.15))
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("sicnv", [
        (0, "#182978"), (.30, "#4A63B0"), (.47, "#FFFFFF"), (.53, "#FFFFFF"),
        (.70, "#C84D4D"), (1, "#8B0F1A")], N=1024)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=1.0, vmax=vmax)

    nr, ng = heat.shape
    fig = plt.figure(figsize=(11.0, 5.6), dpi=int(get("plot.dpi", 300)))
    ax = fig.add_axes([0.05, 0.11, 0.80, 0.70])
    bar = fig.add_axes([0.86, 0.11, 0.02, 0.70])
    ax.imshow(heat, cmap=cmap, norm=norm, interpolation="none", aspect="auto",
              origin="upper", extent=(-.5, ng - .5, nr - .5, -.5), rasterized=True)

    # thin horizontal separators between the Ref block and each obs layer block
    for i in range(1, nr):
        if block_keys[i] != block_keys[i - 1]:
            ax.axhline(i - .5, color="#333333", lw=0.6)

    # chromosome boundaries / ticks
    chr_centers, chr_labels, seen = [], [], None
    xs = np.arange(ng)
    for chrom, t in go.groupby("chr", sort=False):
        pos = np.array([gene_rank[g] for g in t.index])
        # positions within the sorted gene list are contiguous by construction
        pos = np.arange(len(genes))[np.isin(genes, t.index)]
        if len(pos) == 0:
            continue
        chr_centers.append(pos.mean())
        chr_labels.append(chrom.replace("chr", ""))
        if seen is not None:
            ax.axvline(pos.min() - .5, color="#222222", lw=0.6)
        seen = chrom
    ax.set_xticks(chr_centers, chr_labels, fontsize=7)
    ax.set_yticks([])
    ax.set_xlim(-.5, ng - .5)
    ax.set_title("Genome-wide denoised siCNV", fontsize=10, fontweight="bold", loc="left")

    # target region annotation
    tchr = get("target.chr", "chr9"); t0 = float(get("target.start", 21000000)); t1 = float(get("target.end", 22500000))
    region_idx = [i for i, g in enumerate(genes) if go.loc[g, "chr"] == tchr and t0 <= go.loc[g, "start"] <= t1]
    if region_idx:
        ax.axvspan(min(region_idx) - .5, max(region_idx) + .5, color="none",
                   edgecolor="#B80F2A", lw=1.2, fill=False)
        ax.text(np.mean(region_idx), 1.015, "%s %s" % (tchr, ",".join(get("target.core_genes", []))),
                ha="center", va="bottom", fontsize=7.5, color="#B80F2A", fontstyle="italic",
                transform=ax.get_xaxis_transform(), clip_on=False)

    # group colour bar
    bar.set_ylim(nr - .5, -.5); bar.set_xlim(0, 1); bar.set_xticks([]); bar.set_yticks([])
    from matplotlib.patches import Rectangle
    for j, (name, c) in enumerate(col_labels):
        L = layer_of.get(c, None)
        col = LAYER_COLORS.get(L, "#1E9E55" if name == "Ref" else "#cccccc")
        bar.add_patch(Rectangle((0, j - .5), 1, 1, facecolor=col, edgecolor="none"))
    bar.set_title("Class", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=int(get("plot.dpi", 300)), bbox_inches="tight")
    plt.close(fig)
    return out_png


def cohort_plot(plt, calls, out_png, cfg, get):
    if calls is None or len(calls) == 0:
        return None
    layers = get("classification.layer_order", list(LAYER_COLORS.keys()))
    if "Unclassified" in calls["layer"].values and "Unclassified" not in layers:
        layers = list(layers) + ["Unclassified"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # stacked layer counts per sample
    tab = calls.groupby(["sample_id", "layer"]).size().unstack(fill_value=0)
    tab = tab.reindex(columns=[L for L in layers if L in tab.columns])
    bottom = np.zeros(len(tab))
    for L in tab.columns:
        axes[0].bar(tab.index.astype(str), tab[L].values, bottom=bottom,
                    color=LAYER_COLORS.get(L, "#888888"), label=L)
        bottom += tab[L].values
    axes[0].set_ylabel("# clones"); axes[0].set_title("Layer composition per sample", fontsize=9, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend(fontsize=5, frameon=False, ncol=1)
    # distribution of chr9p21 CNV by layer
    for L in layers:
        sub = calls[calls["layer"] == L]
        if len(sub):
            y = pd.to_numeric(sub.get("chr9p21_cnv_pre"), errors="coerce").dropna().values
            if len(y):
                axes[1].scatter(np.full(len(y), layers.index(L)) + np.random.uniform(-0.08, 0.08, len(y)),
                                y, s=16, color=LAYER_COLORS.get(L, "#888888"), alpha=0.8)
    # Per-sample calibration may differ; a universal cohort threshold is misleading.
    axes[1].set_xticks(range(len(layers)), [L.replace("_", "\n") for L in layers], fontsize=6)
    axes[1].set_ylabel("chr9p21 CNV (pre-denoise)")
    axes[1].set_title("chr9p21 CNV across layers", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=int(get("plot.dpi", 300)), bbox_inches="tight")
    plt.close(fig)
    return out_png


def main():
    ap = argparse.ArgumentParser(description="Stage 4: CNV summary figures")
    ap.add_argument("--sample-id", default="sample")
    ap.add_argument("--sample-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cohort-mode", action="store_true")
    ap.add_argument("--cohort-dir", default=None)
    args = ap.parse_args()

    tmp_dir = common.resolve_tmp_dir(args.tmp_dir)
    for k in ("TMPDIR", "TEMP", "TMP", "MPLCONFIGDIR"):
        os.environ.setdefault(k, tmp_dir)
    default_cfg = Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml"
    cfg = common.load_config_with_defaults(args.config, default_cfg)
    get = lambda k, d=None: common.cfg_get(cfg, k, d)  # noqa: E731
    dpi = int(get("plot.dpi", 300))
    plt = setup_mpl(tmp_dir, dpi)
    log = common.Logger(args.sample_id, os.path.join(tmp_dir, "logs", "%s_stage4.log" % args.sample_id))

    if args.cohort_mode:
        cohort_dir = args.cohort_dir or args.out_dir
        out_dir = common.ensure_dir(args.out_dir or os.path.join(cohort_dir or ".", "figures"))
        parts = []
        if cohort_dir and os.path.isdir(cohort_dir):
            for sub in sorted(os.listdir(cohort_dir)):
                p = os.path.join(cohort_dir, sub, "clonal_analysis", "all_clones_9p21_loss_calls.csv")
                if os.path.exists(p):
                    d = pd.read_csv(p); d["sample_id"] = sub; parts.append(d)
        if not parts:
            log("cohort-mode: no per-sample clone tables found under %s", cohort_dir)
            return
        calls = pd.concat(parts, ignore_index=True)
        out_png = os.path.join(out_dir, "cohort_9p21_layer_summary.png")
        cohort_plot(plt, calls, out_png, cfg, get)
        log("wrote %s", out_png)
        log.close()
        return

    if not args.sample_dir:
        raise SystemExit("--sample-dir is required (or use --cohort-mode)")
    out_dir = common.ensure_dir(args.out_dir or os.path.join(args.sample_dir, "figures"))
    dirs = {"inputs": os.path.join(args.sample_dir, "inputs"),
            "infercnv": os.path.join(args.sample_dir, "infercnv"),
            "clonal": os.path.join(args.sample_dir, "clonal_analysis")}

    log("=== Stage 4: figures for %s ===", args.sample_id)
    calls_p = os.path.join(dirs["clonal"], "all_clones_9p21_loss_calls.csv")
    clones = pd.read_csv(calls_p) if os.path.exists(calls_p) else None
    p1 = scatter_sample(plt, clones, args.sample_id, os.path.join(out_dir, "dual_evidence_clone_scatter.png"), cfg, get)
    if p1:
        log("wrote %s", p1)
    p2 = heatmap_sample(plt, dirs, os.path.join(out_dir, "genomewide_sicnv_heatmap.png"), cfg, get, log)
    if p2:
        log("wrote %s", p2)
    if not p1 and not p2:
        log("no figures produced (missing inputs)")
    log.close()


if __name__ == "__main__":
    main()
