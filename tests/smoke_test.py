#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""End-to-end smoke test for spatialinfercnv_9p21_mtap_batch.

Runs entirely inside ``<project_root>/tmp/smoke_batch_test`` (never system /tmp):

  1. synthesise two mini samples (h5ad + gene_order) with a planted 9p21/MTAP
     loss clone, an intact clone and diploid references;
  2. run Stage 1 through run_batch;
  3. simulate Stage-2 products (inferCNV matrices) from the Stage-1 outputs;
  4. run Stage 3 + Stage 4 through run_batch (--stages 1,3,4 --resume);
  5. verify run_batch --dry-run composes the Stage-2 command;
  6. verify the R script parses cleanly with Rscript.

Usage:
    python tests/smoke_test.py [--python-bin PY] [--rscript-bin RS] [--work-dir DIR]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent                       # batch project dir
PROJECT_ROOT = TESTS_DIR.parents[2]           # repository root (for tmp/)
SCRIPTS = ROOT / "scripts"

AUTOSOME_ARMS = []
for _i in range(1, 23):
    if _i not in (13, 14, 15, 21, 22):
        AUTOSOME_ARMS.append("chr%dp" % _i)
    AUTOSOME_ARMS.append("chr%dq" % _i)


def log(msg):
    print("[smoke] " + msg, flush=True)


def run(cmd, env=None, check=True):
    log("$ " + " ".join(str(c) for c in cmd))
    p = subprocess.run([str(c) for c in cmd], env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    if check and p.returncode != 0:
        print(p.stdout[-4000:])
        raise SystemExit("command failed (%d): %s" % (p.returncode, " ".join(str(c) for c in cmd)))
    return p


# --------------------------------------------------------------------------- gene panel
def build_panel():
    rows = []  # (gene, chr, start, base_lambda, kind)
    for c in range(1, 23):
        for k in range(1, 4):
            rows.append(("G%d_%d" % (c, k), "chr%d" % c, 1_000_000 * k + c * 100, 3.0, "filler"))
    # chr9 core + p/q flanks
    for g, st in [("MTAP", 21_800_000), ("CDKN2A", 21_977_000), ("CDKN2B", 22_000_000)]:
        rows.append((g, "chr9", st, 10.0, "core"))
    for k in range(1, 9):
        rows.append(("G9P%d" % k, "chr9", 1_000_000 * k, 4.0, "filler"))
    for k in range(1, 7):
        rows.append(("G9Q%d" % k, "chr9", 50_000_000 + 5_000_000 * k, 4.0, "filler"))
    # lineage / marker genes
    rows += [("EPCAM", "chr2", 80_000_000, 3.0, "marker"),
             ("CLDN18", "chr3", 100_000_000, 3.0, "marker"),
             ("MKI67", "chr10", 120_000_000, 3.0, "marker"),
             ("ERBB2", "chr17", 40_000_000, 3.0, "marker"),
             ("MUC5AC", "chr11", 1_200_000, 3.0, "marker")]
    return rows


def write_gene_order(path, panel):
    df = pd.DataFrame([(g, c, s, s + 5000) for (g, c, s, _, _) in panel],
                      columns=["gene", "chr", "start", "end"])
    df.to_csv(path, sep="\t", header=False, index=False)


# --------------------------------------------------------------------------- synthetic sample
def make_sample(sample_id, h5ad_path, panel, seed):
    import anndata as ad
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    genes = [p[0] for p in panel]
    base = np.array([p[3] for p in panel], dtype=float)
    kind = [p[4] for p in panel]
    gi = {g: i for i, g in enumerate(genes)}
    epi_mask_g = np.array([k in ("core", "filler", "marker") for k in kind])  # placeholder
    epcam_i, cldn_i = gi["EPCAM"], gi["CLDN18"]
    core_idx = [gi[g] for g in ("MTAP", "CDKN2A", "CDKN2B")]

    cells = []  # dict(x,y,roi,type,subtype,clone)

    def add_epi(n, roi, xr, clone):
        for _ in range(n):
            cells.append(dict(x=rng.uniform(*xr), y=rng.uniform(0, 300), roi=roi,
                              type="Epithelial cells", subtype="Invasive Epi", clone=clone))

    def add_ref(n, roi):
        ref_types = ["T cells", "B cells", "Myeloid cells", "Endothelial cells", "Fibroblasts", "Pericytes"]
        for k in range(n):
            cells.append(dict(x=rng.uniform(0, 300), y=rng.uniform(0, 300), roi=roi,
                              type=ref_types[k % len(ref_types)], subtype="", clone="ref"))

    add_epi(240, "roi1", (0, 100), "loss")     # left band  -> 9p21/MTAP loss
    add_epi(240, "roi1", (200, 300), "intact")  # right band -> intact
    add_ref(300, "roi1")
    add_epi(240, "roi2", (0, 300), "intact")
    add_ref(300, "roi2")

    n = len(cells)
    lam = np.tile(base, (n, 1))
    # block non-core / basal expression by clone
    for r, c in enumerate(cells):
        if c["clone"] == "loss":
            for j in core_idx:
                lam[r, j] = 0.0
        if c["type"] == "Epithelial cells":
            lam[r, epcam_i] = 15.0
            lam[r, cldn_i] = 15.0
        else:                       # references: no epithelial contamination
            lam[r, epcam_i] = 0.0
            lam[r, cldn_i] = 0.0
        lam[r] = lam[r] * rng.lognormal(0.0, 0.15)
    counts = rng.poisson(lam).astype(np.int32)
    X = sp.csr_matrix(counts)

    obs = pd.DataFrame({
        "celltype": [c["type"] for c in cells],
        "subtype": [c["subtype"] for c in cells],
        "roi": [c["roi"] for c in cells],
        "spot_class": ["singlet"] * n,
        "true_clone": [c["clone"] for c in cells],
    }, index=["%s_%d" % (sample_id, i) for i in range(n)])
    var = pd.DataFrame({"gene_ids": ["ENSG%08d" % (i + 1) for i in range(len(genes))]},
                       index=genes)
    a = ad.AnnData(X=X, obs=obs, var=var)
    a.obsm["spatial"] = np.array([[c["x"], c["y"]] for c in cells], dtype=float)
    a.write_h5ad(h5ad_path)
    log("wrote %s (%d cells x %d genes)" % (h5ad_path, n, len(genes)))


# --------------------------------------------------------------------------- stage-2 simulation
def simulate_stage2(sample_dir, seed):
    inputs = Path(sample_dir) / "inputs"
    out = Path(sample_dir) / "infercnv"
    ex = out / "extracted"
    ex.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    meta = pd.read_csv(inputs / "metacell_metadata.csv")
    go = pd.read_csv(inputs / "gene_order_autosomes.tsv", sep="\t", header=None,
                     names=["gene", "chr", "start", "end"])
    genes_all = go["gene"].tolist()

    mtap_col = "MTAP_cp10k" if "MTAP_cp10k" in meta.columns else None
    mc = meta["metacell_id"].tolist()
    is_ref = meta["is_reference"].astype(bool).values
    loss = np.zeros(len(meta), dtype=bool)
    if mtap_col:
        loss = (~is_ref) & (pd.to_numeric(meta[mtap_col], errors="coerce").fillna(0).values < 5.0)

    # per-metacell summary
    summ = pd.DataFrame({
        "metacell_id": mc, "group_name": meta["group_name"].values,
        "is_reference": is_ref,
        "infercnv_subcluster": [("%s_sc%d" % (r, 1 if l else 2)) for r, l in zip(meta["roi_id"], loss)],
        "chr9p21_cnv_pre": np.where(loss, 0.86, 1.0) + rng.normal(0, 0.005, len(meta)),
        "chr9p_cnv_pre": np.where(loss, 0.88, 1.0) + rng.normal(0, 0.005, len(meta)),
        "chr9q_cnv_pre": 1.0 + rng.normal(0, 0.005, len(meta)),
        "chr9p21_cnv_den": np.where(loss, 0.90, 1.0) + rng.normal(0, 0.005, len(meta)),
        "chr9p_cnv_den": np.where(loss, 0.91, 1.0) + rng.normal(0, 0.005, len(meta)),
        "chr9q_cnv_den": 1.0 + rng.normal(0, 0.005, len(meta)),
        "hmm_9p21_mean_state": np.where(loss, 2.0, 4.0),
        "hmm_9p21_loss_frac": np.where(loss, 0.80, 0.03),
        "hmm_9p_loss_frac": np.where(loss, 0.80, 0.03),
        "genome_cnv_burden_pre": rng.uniform(0.0005, 0.002, len(meta)),
        "genome_cnv_burden_den": rng.uniform(0.0005, 0.002, len(meta)),
        "MTAP_cnv_pre": np.where(loss, 0.82, 1.0),
        "CDKN2A_cnv_pre": np.where(loss, 0.82, 1.0),
        "CDKN2B_cnv_pre": np.where(loss, 0.82, 1.0),
    })
    summ.to_csv(ex / "metacell_cnv_summary.csv", index=False)

    # arm matrix: background arms are exactly diploid in this fixture, so the
    # planted chr9p loss is the only varying axis and Ward separates it cleanly.
    arm = pd.DataFrame({"metacell_id": mc})
    for a in AUTOSOME_ARMS:
        arm[a] = 1.0
    arm["chr9p"] = np.where(loss, 0.85, 1.0)
    arm.to_csv(ex / "arm_cnv_pre_denoise.csv.gz", index=False, compression="gzip")
    arm.to_csv(ex / "arm_cnv_denoised.csv.gz", index=False, compression="gzip")

    # chr9 gene matrix
    chr9 = go[go["chr"] == "chr9"].copy()
    chr9["arm"] = np.where(chr9["start"] < 47_300_000, "p", "q")
    gam = pd.DataFrame({"gene": chr9["gene"].values})
    for j, m in enumerate(mc):
        vals = 1.0 + rng.normal(0, 0.01, len(chr9))
        if loss[j]:
            vals[chr9["arm"].values == "p"] = 0.86 + rng.normal(0, 0.01, int((chr9["arm"] == "p").sum()))
        gam[m] = vals
    gam.to_csv(ex / "chr9_genes_pre_denoise.csv.gz", index=False, compression="gzip")
    gam.to_csv(ex / "chr9_genes_denoised.csv.gz", index=False, compression="gzip")
    gam.to_csv(ex / "chr9_genes_hmm_i6.csv.gz", index=False, compression="gzip")

    ret = pd.DataFrame({
        "gene": chr9["gene"].values, "chr": "chr9",
        "start": chr9["start"].values, "end": chr9["end"].values,
        "arm": chr9["arm"].values,
        "in_target_region": (chr9["start"].values >= 21_000_000) & (chr9["start"].values <= 22_500_000),
        "in_core_genes": chr9["gene"].isin(["MTAP", "CDKN2A", "CDKN2B"]).values,
    })
    ret.to_csv(ex / "retained_chr9_genes.csv", index=False)
    ret.to_csv(ex / "retained_targetchr_genes.csv", index=False)

    # subtree table: one root node per observation ROI group
    rows = []
    obs_meta = meta[~is_ref]
    for gname, dd in obs_meta.groupby("group_name"):
        for b in dd["metacell_id"]:
            rows.append(dict(tree_id=gname, tree_index=0, Node="Node_root",
                             n_tips=len(dd), Barcode=b))
    pd.DataFrame(rows).to_csv(ex / "SpatialInferCNV_subtrees.csv", index=False)
    (ex / "SUCCESS").write_text("SUCCESS (simulated)\n")

    # denoised observation / reference matrices for the Stage-4 heatmap
    go_idx = {g: i for i, g in enumerate(genes_all)}
    chr9p_genes = set(chr9.loc[chr9["arm"] == "p", "gene"])
    obs_cols = [m for m, r in zip(mc, is_ref) if not r]
    ref_cols = [m for m, r in zip(mc, is_ref) if r]

    def write_mat(path, cols):
        with open(path, "w") as fh:
            fh.write("gene\t" + "\t".join(cols) + "\n")
            for g in genes_all:
                row = [g]
                for c in cols:
                    j = mc.index(c)
                    v = 1.0 + rng.normal(0, 0.01)
                    if loss[j] and g in chr9p_genes:
                        v = 0.86 + rng.normal(0, 0.01)
                    row.append("%.5f" % v)
                fh.write("\t".join(row) + "\n")

    write_mat(out / "infercnv.observations.txt", obs_cols)
    write_mat(out / "infercnv.references.txt", ref_cols)
    log("simulated Stage-2 outputs for %s (obs=%d ref=%d, loss metacells=%d)"
        % (Path(sample_dir).name, len(obs_cols), len(ref_cols), int(loss.sum())))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--rscript-bin", default=shutil.which("Rscript") or "Rscript")
    ap.add_argument("--work-dir", default=None)
    args = ap.parse_args()

    work = Path(args.work_dir) if args.work_dir else (PROJECT_ROOT / "tmp" / "smoke_batch_test")
    work = work.resolve()
    real = str(work)
    if real == "/tmp" or real.startswith("/tmp/"):
        raise SystemExit("Refusing to write smoke test under /tmp; choose a project-local --work-dir")
    if work.exists():
        shutil.rmtree(work)      # our own scratch dir, safe to recreate
    (work / "tmp").mkdir(parents=True)
    results = work / "results"
    log("work dir: %s" % work)
    log("python: %s" % args.python_bin)

    py = args.python_bin
    rs = args.rscript_bin

    # ---------------------------------------------------------------- synthesise
    panel = build_panel()
    gene_order = work / "gene_order.tsv"
    write_gene_order(gene_order, panel)

    sample_rows = []
    for sid, seed in [("smokeA", 11), ("smokeB", 22)]:
        h5 = work / ("%s.h5ad" % sid)
        make_sample(sid, h5, panel, seed)
        sample_rows.append(dict(sample_id=sid, h5ad_path=str(h5), celltype_csv="",
                                fov_polygon_csv="", platform="xenium",
                                spatial_unit="metacell", counts_layer=""))
    pd.DataFrame(sample_rows).to_csv(work / "samples.csv", index=False)

    # config: default overridden for tiny synthetic data
    sys.path.insert(0, str(SCRIPTS))
    import common
    import yaml
    cfg = common.load_config(str(ROOT / "configs" / "default_config.yaml"))
    cfg["seed"] = 7
    cfg["gene_order_path"] = str(gene_order)
    cfg["obs"] = {"celltype_col": "celltype", "subtype_col": "subtype", "roi_col": "roi",
                  "spot_class_col": "spot_class", "cell_id_col": None,
                  "total_counts_col": None, "x_col": None, "y_col": None}
    cfg["selection"] = {"observation": {"celltype": ["Epithelial cells"], "roi": ["roi1", "roi2"]},
                        "reference": {"true_clone": ["ref"]}}
    cfg["spatial"]["coordinate_unit"] = "um"
    cfg["metacell"]["min_tc"] = 50
    cfg["clustering"].update({"min_cells_per_core": 6, "min_cluster_size": 2,
                              "K_candidates": [2, 3], "silhouette_min": 0.05})
    cfg_path = work / "config.yaml"
    with open(cfg_path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)

    env = os.environ.copy()
    for k in ("TMPDIR", "TEMP", "TMP"):
        env[k] = str(work / "tmp")

    def batch(stages, out_dir=results, extra=None):
        cmd = [py, str(ROOT / "run_batch.py"),
               "--samples", str(work / "samples.csv"), "--config", str(cfg_path),
               "--stages", stages, "--out-dir", str(out_dir),
               "--tmp-dir", str(work / "tmp"), "--threads", "2",
               "--python-bin", py, "--rscript-bin", rs]
        if extra:
            cmd += extra
        return run(cmd, env=env)

    # ---------------------------------------------------------------- Stage 1
    log("=== run_batch --stages 1 ===")
    batch("1")

    # ---------------------------------------------------------------- simulate Stage 2
    log("=== simulate Stage 2 ===")
    for idx, r in enumerate(sample_rows):
        simulate_stage2(results / r["sample_id"], seed=101 + 101 * idx)

    # ---------------------------------------------------------------- Stages 1,3,4 (resume skips 1)
    log("=== run_batch --stages 1,3,4 --resume ===")
    batch("1,3,4", extra=["--resume"])

    # ---------------------------------------------------------------- dry-run incl. Stage 2
    log("=== run_batch --dry-run --stages 1,2,3,4 ===")
    batch("1,2,3,4", out_dir=work / "results_dry", extra=["--dry-run"])

    # ---------------------------------------------------------------- assertions
    log("=== verifying outputs ===")
    problems = []
    for r in sample_rows:
        sid = r["sample_id"]
        sdir = results / sid
        checks = {
            "inputs/counts.mtx": sdir / "inputs" / "counts.mtx",
            "inputs/annotations.txt": sdir / "inputs" / "annotations.txt",
            "inputs/gene_order_autosomes.tsv": sdir / "inputs" / "gene_order_autosomes.tsv",
            "clonal_analysis/all_clones_9p21_loss_calls.csv": sdir / "clonal_analysis" / "all_clones_9p21_loss_calls.csv",
            "clonal_analysis/roi_level_9p21_summary.csv": sdir / "clonal_analysis" / "roi_level_9p21_summary.csv",
            "validation/sensitivity_grid_results.csv": sdir / "validation" / "sensitivity_grid_results.csv",
            "figures/dual_evidence_clone_scatter.png": sdir / "figures" / "dual_evidence_clone_scatter.png",
            "figures/genomewide_sicnv_heatmap.png": sdir / "figures" / "genomewide_sicnv_heatmap.png",
        }
        for name, p in checks.items():
            if not p.exists():
                problems.append("%s: missing %s" % (sid, name))
            elif name.endswith(".png") and p.stat().st_size == 0:
                problems.append("%s: empty figure %s" % (sid, name))
        calls_p = sdir / "clonal_analysis" / "all_clones_9p21_loss_calls.csv"
        if calls_p.exists():
            calls = pd.read_csv(calls_p)
            loss_layers = {"9p21_MTAP_CoDel", "9p21_Loss_MTAP_Intact"}
            if not (set(calls["layer"]) & loss_layers):
                problems.append("%s: no 9p21-loss layer called" % sid)
            if "9p21_MTAP_Intact" not in set(calls["layer"]):
                problems.append("%s: no intact malignant layer" % sid)

    for f in ["cohort_all_clones_9p21_loss_calls.csv", "cohort_roi_level_9p21_summary.csv",
              "batch_run_summary.csv"]:
        if not (results / f).exists():
            problems.append("cohort: missing %s" % f)

    dry_summary = work / "results_dry" / "batch_run_summary.csv"
    if not dry_summary.exists():
        problems.append("dry-run: missing batch_run_summary.csv")
    else:
        ds = pd.read_csv(dry_summary)
        if "DRY_RUN" not in set(ds["status"]):
            problems.append("dry-run: no DRY_RUN rows")
        if not ds["command"].astype(str).str.contains("02_run_spatialinfercnv.R").any():
            problems.append("dry-run: Stage-2 command not composed")

    # ---------------------------------------------------------------- R parse check
    log("=== R parse check ===")
    p = run([rs, "--vanilla", "-e",
             "parse('%s'); cat('R_PARSE_OK\\n')" % (SCRIPTS / "02_run_spatialinfercnv.R")],
            check=False)
    if "R_PARSE_OK" not in p.stdout:
        problems.append("R parse failed:\n" + p.stdout[-2000:])

    # provenance sanity: shipped package files must not bake an absolute home path
    log("=== provenance check: grep package for absolute home path ===")
    # generic user-home prefix (e.g. POSIX home dirs); assembled from pieces so this
    # pattern does not match its own source text
    home_re = re.compile("/" + "(?:home|Users)" + "/" + "[A-Za-z0-9._-]+" + "/")
    scan_suffixes = {".py", ".r", ".md", ".yaml", ".yml", ".csv", ".tsv", ".txt", ".example"}
    leaked = []
    for fp in ROOT.rglob("*"):
        if not fp.is_file() or "__pycache__" in fp.parts or ".git" in fp.parts:
            continue
        if fp.suffix.lower() not in scan_suffixes:
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if home_re.search(text):
            leaked.append(str(fp.relative_to(ROOT)))
    if leaked:
        problems.append("absolute home path leaked in shipped files: " + ", ".join(leaked))

    if problems:
        print("\nSMOKE TEST FAILED:")
        for prob in problems:
            print("  - " + prob)
        raise SystemExit(1)

    log("SMOKE TEST PASSED")
    print("\nSummary:")
    calls = pd.read_csv(results / "cohort_all_clones_9p21_loss_calls.csv")
    print(calls.groupby(["sample_id", "layer"]).size().to_string())


if __name__ == "__main__":
    main()
