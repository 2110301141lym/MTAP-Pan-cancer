#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Batch orchestrator for spatialinfercnv_9p21_mtap_batch.

Reads a ``samples.csv`` + ``config.yaml``, runs Stages 1-4 per sample under an
isolated scratch directory, records per-sample timing/status, then aggregates a
cohort table and (optionally) a cohort figure.

Example
-------
python run_batch.py \
  --samples configs/samples.csv --config configs/default_config.yaml \
  --stages 1,2,3,4 --out-dir results --tmp-dir tmp --threads 8 \
  [--samples-subset A,B] [--resume] [--dry-run] \
  [--python-bin /path/to/python] [--rscript-bin /path/to/Rscript]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import common  # noqa: E402

STAGE_NAMES = {1: "prepare_inputs", 2: "spatialinfercnv", 3: "call_clones", 4: "plot"}


def parse_stages(s):
    if s is None:
        return [1, 2, 3, 4]
    return sorted({int(x) for x in str(s).replace(" ", "").split(",") if x != ""})


def sentinel_for(stage, sdir):
    if stage == 1:
        return os.path.join(sdir, "inputs", "annotations.txt")
    if stage == 2:
        return os.path.join(sdir, "infercnv", "extracted", "SUCCESS")
    if stage == 3:
        return os.path.join(sdir, "clonal_analysis", "all_clones_9p21_loss_calls.csv")
    if stage == 4:
        figdir = os.path.join(sdir, "figures")
        if os.path.isdir(figdir) and any(f.endswith(".png") for f in os.listdir(figdir)):
            return figdir
    return None


def build_commands(stage, row, cfg, get, sdir, out_dir, tmp_dir, args, config_path=None):
    py = args.python_bin
    rs = args.rscript_bin
    sample_id = row["sample_id"]
    config_path = config_path or args.config
    platform = str(row.get("platform", "xenium") or "xenium")
    spatial_unit = str(row.get("spatial_unit", "") or "") or get("spatial.spatial_unit", "metacell")
    counts_layer = str(row.get("counts_layer", "") or "")
    celltype_csv = str(row.get("celltype_csv", "") or "")
    fov_csv = str(row.get("fov_polygon_csv", "") or "")

    if stage == 1:
        cmd = [py, str(ROOT / "scripts" / "01_prepare_inputs.py"),
               "--sample-id", sample_id, "--h5ad", str(row["h5ad_path"]),
               "--config", str(config_path), "--out-dir", os.path.join(sdir, "inputs"),
               "--tmp-dir", tmp_dir, "--platform", platform, "--spatial-unit", spatial_unit]
        if celltype_csv:
            cmd += ["--celltype-csv", celltype_csv]
        if fov_csv:
            cmd += ["--fov-csv", fov_csv]
        if counts_layer:
            cmd += ["--counts-layer", counts_layer]
        return cmd
    if stage == 2:
        window = get("infercnv.window_length")
        if window is None:
            window = get("infercnv.window_length_xenium", 25) if platform == "xenium" else get("infercnv.window_length_visium", 101)
        core_genes = get("target.core_genes", ["MTAP", "CDKN2A", "CDKN2B"])
        cmd = [rs, "--vanilla", str(ROOT / "scripts" / "02_run_spatialinfercnv.R"),
               "--input-dir", os.path.join(sdir, "inputs"),
               "--out-dir", os.path.join(sdir, "infercnv"),
               "--tmp-dir", tmp_dir,
               "--window-length", str(int(window)),
               "--cutoff", str(get("infercnv.cutoff", 0.1)),
               "--sd-amplifier", str(get("infercnv.sd_amplifier", 1.5)),
               "--threads", str(args.threads),
               "--target-chr", str(get("target.chr", "chr9")),
               "--target-start", str(int(get("target.start", 21000000))),
               "--target-end", str(int(get("target.end", 22500000))),
               "--core-genes", ",".join(core_genes),
               "--analysis-mode", str(get("infercnv.analysis_mode", "subclusters")),
               "--partition-method", str(get("infercnv.tumor_subcluster_partition_method", "leiden")),
               "--leiden-resolution", str(get("infercnv.leiden_resolution", "auto")),
               "--hmm-type", str(get("infercnv.hmm_type", "i6")),
               "--bayes-max-p-normal", str(get("infercnv.bayes_max_p_normal", 0)),
               "--seed", str(int(get("seed", 1))),
               "--resume", "true" if (args.resume and get("infercnv.resume_mode", True)) else "false"]
        return cmd
    if stage == 3:
        cmd = [py, str(ROOT / "scripts" / "03_call_9p21_mtap_clones.py"),
               "--sample-id", sample_id, "--sample-dir", sdir,
               "--config", str(config_path), "--tmp-dir", tmp_dir]
        h5 = str(row.get("h5ad_path", "") or "")
        if h5 and os.path.exists(h5):
            cmd += ["--h5ad", h5]
        return cmd
    if stage == 4:
        return [py, str(ROOT / "scripts" / "04_plot_cnv_summary.py"),
                "--sample-id", sample_id, "--sample-dir", sdir,
                "--config", str(config_path), "--tmp-dir", tmp_dir,
                "--out-dir", os.path.join(sdir, "figures")]
    raise ValueError("Unknown stage %s" % stage)


def run_cmd(cmd, env, log_path):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w") as lf:
        lf.write("CMD: %s\n\n" % " ".join(cmd)); lf.flush()
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.time() - t0


def aggregate_cohort(out_dir, log):
    calls, rois = [], []
    if not os.path.isdir(out_dir):
        return
    for sub in sorted(os.listdir(out_dir)):
        sdir = os.path.join(out_dir, sub)
        cp = os.path.join(sdir, "clonal_analysis", "all_clones_9p21_loss_calls.csv")
        rp = os.path.join(sdir, "clonal_analysis", "roi_level_9p21_summary.csv")
        if os.path.exists(cp):
            d = pd.read_csv(cp); d.insert(0, "sample_id", sub); calls.append(d)
        if os.path.exists(rp):
            d = pd.read_csv(rp); d.insert(0, "sample_id", sub); rois.append(d)
    if calls:
        pd.concat(calls, ignore_index=True).to_csv(
            os.path.join(out_dir, "cohort_all_clones_9p21_loss_calls.csv"), index=False)
        log("cohort clones: %d rows", sum(len(c) for c in calls))
    if rois:
        pd.concat(rois, ignore_index=True).to_csv(
            os.path.join(out_dir, "cohort_roi_level_9p21_summary.csv"), index=False)
        log("cohort ROI summary: %d rows", sum(len(r) for r in rois))


def main():
    ap = argparse.ArgumentParser(description="Batch orchestrator")
    ap.add_argument("--samples", default="samples.csv")
    ap.add_argument("--config", default=str(ROOT / "configs" / "default_config.yaml"))
    ap.add_argument("--stages", default="1,2,3,4")
    ap.add_argument("--samples-subset", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--python-bin", default=sys.executable)
    ap.add_argument("--rscript-bin", default=shutil.which("Rscript") or "Rscript")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    tmp_dir = common.resolve_tmp_dir(args.tmp_dir)
    out_dir = common.ensure_dir(args.out_dir)
    log = common.Logger("batch", os.path.join(tmp_dir, "logs", "batch_run.log"))
    stages = parse_stages(args.stages)

    cfg = common.load_config_with_defaults(args.config, ROOT / "configs" / "default_config.yaml")
    get = lambda k, d=None: common.cfg_get(cfg, k, d)  # noqa: E731

    samples = pd.read_csv(args.samples, dtype=str).fillna("")
    if "sample_id" not in samples.columns or "h5ad_path" not in samples.columns:
        raise SystemExit("samples.csv must contain sample_id and h5ad_path columns")
    if args.samples_subset:
        keep = {s.strip() for s in args.samples_subset.split(",") if s.strip()}
        samples = samples[samples["sample_id"].isin(keep)].reset_index(drop=True)
    log("samples=%d stages=%s out=%s tmp=%s", len(samples), stages, out_dir, tmp_dir)

    env = os.environ.copy()
    for k in ("TMPDIR", "TEMP", "TMP"):
        env[k] = tmp_dir
    env["MPLCONFIGDIR"] = os.path.join(tmp_dir, "mpl")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    summary = []
    for _, row in samples.iterrows():
        sample_id = str(row["sample_id"])
        sdir = os.path.join(out_dir, sample_id)
        common.ensure_dir(sdir)
        # A cohort can contain different tumor lineages, panels and calibrations.
        sample_cfg = cfg
        override = str(row.get("config_path", "") or "")
        if override:
            override_path = Path(override).expanduser()
            if not override_path.is_absolute():
                override_path = Path(args.samples).resolve().parent / override_path
            sample_cfg = common._deep_merge(cfg, common.load_config(override_path))
        effective_path = Path(sdir) / "run_metadata" / "effective_config.yaml"
        if args.resume and effective_path.exists() and common.load_config(effective_path) != sample_cfg:
            raise SystemExit("%s: configuration changed; use a fresh output directory or rerun without --resume" % sample_id)
        if args.resume and os.path.exists(os.path.join(sdir, "inputs", "annotations.txt")) and not os.path.exists(os.path.join(sdir, "inputs", "preparation_manifest.json")):
            raise SystemExit("%s: legacy Stage-1 outputs; rerun all stages without --resume (schema v2)" % sample_id)
        effective_path.parent.mkdir(parents=True, exist_ok=True)
        with effective_path.open("w") as fh:
            common.yaml.safe_dump(sample_cfg, fh, sort_keys=False)
        sample_get = lambda k, d=None: common.cfg_get(sample_cfg, k, d)
        sample_t0 = time.time()
        status_overall = "OK"
        for stage in stages:
            sentinel = sentinel_for(stage, sdir)
            cmd = build_commands(stage, row, sample_cfg, sample_get, sdir, out_dir, tmp_dir, args, effective_path)
            rec = dict(sample_id=sample_id, stage=stage, stage_name=STAGE_NAMES.get(stage, str(stage)),
                       status="", exit_code="", elapsed_sec="", start_time="", end_time="",
                       log_file="", command=" ".join(cmd))
            if args.resume and sentinel and os.path.exists(sentinel):
                rec.update(status="SKIPPED(resume)", exit_code=0, elapsed_sec=0.0,
                           start_time=datetime.now().isoformat(timespec="seconds"),
                           end_time=datetime.now().isoformat(timespec="seconds"))
                summary.append(rec)
                log("[%s] stage %d skipped (resume)", sample_id, stage)
                continue
            if args.dry_run:
                rec.update(status="DRY_RUN", exit_code="", elapsed_sec="",
                           start_time="", end_time="")
                summary.append(rec)
                log("[%s] stage %d DRY-RUN: %s", sample_id, stage, rec["command"])
                continue
            # validate h5ad for stages that need it
            if stage in (1, 3) and not os.path.exists(str(row.get("h5ad_path", ""))):
                rec.update(status="FAIL(missing h5ad)", exit_code="", elapsed_sec="")
                summary.append(rec); status_overall = "FAIL"
                log("[%s] stage %d FAIL: h5ad not found", sample_id, stage)
                break
            log_path = os.path.join(tmp_dir, "logs", "%s_stage%d.out" % (sample_id, stage))
            rec["log_file"] = log_path
            t0 = datetime.now()
            rc, secs = run_cmd(cmd, env, log_path)
            t1 = datetime.now()
            rec.update(exit_code=rc, elapsed_sec=round(secs, 2),
                       start_time=t0.isoformat(timespec="seconds"),
                       end_time=t1.isoformat(timespec="seconds"),
                       status="OK" if rc == 0 else "FAIL")
            summary.append(rec)
            log("[%s] stage %d %s (%.1fs) -> %s", sample_id, stage,
                "OK" if rc == 0 else "FAIL(%d)" % rc, secs, log_path)
            if rc != 0:
                status_overall = "FAIL"
                break
        summary.append(dict(sample_id=sample_id, stage="ALL", stage_name="total",
                            status=status_overall, exit_code="",
                            elapsed_sec=round(time.time() - sample_t0, 2),
                            start_time="", end_time="", log_file="", command=""))

    pd.DataFrame(summary).to_csv(os.path.join(out_dir, "batch_run_summary.csv"), index=False)
    log("wrote %s", os.path.join(out_dir, "batch_run_summary.csv"))

    if not args.dry_run and any(s.get("status") in ("OK", "SKIPPED(resume)") for s in summary):
        aggregate_cohort(out_dir, log)
        if 4 in stages:
            cohort_dir = out_dir
            cmd = [args.python_bin, str(ROOT / "scripts" / "04_plot_cnv_summary.py"),
                   "--cohort-mode", "--cohort-dir", cohort_dir,
                   "--out-dir", os.path.join(cohort_dir, "figures"),
                   "--config", str(args.config), "--tmp-dir", tmp_dir, "--sample-id", "cohort"]
            rc, secs = run_cmd(cmd, env, os.path.join(tmp_dir, "logs", "cohort_stage4.out"))
            log("cohort stage4 %s (%.1fs)", "OK" if rc == 0 else "FAIL", secs)
    log("DONE.")
    log.close()


if __name__ == "__main__":
    main()
