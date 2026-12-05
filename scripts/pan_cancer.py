"""Auditable, lineage-independent evidence rules for spatial RNA CNV inference.

CNV values are expression-derived proxies, never absolute DNA copy numbers.
Mixture corrections are explicit models requiring separately supplied cell and
RNA fractions; their outputs do not establish homozygous deletion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import cfg_get

LAYER_ORDER = [
    "9p21_MTAP_CoDel",
    "9p21_Loss_MTAP_Intact",
    "MTAP_Low_NoCNV",
    "9p21_MTAP_Intact",
]
LOSS_LAYERS = LAYER_ORDER[:2]
NO_LOSS_LAYER = "9p21_MTAP_Intact"
UNCLASSIFIED = "Unclassified"  # QC status, not a fifth biological class


def numeric(frame, column, default=np.nan):
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def select_obs_labels(obs, cfg):
    """Explicit obs selectors: AND between columns, OR within each value list.

    Observation and reference selectors are independent and may use different
    obs columns. Cell types never implicitly define either role.
    """
    masks, audit = {}, {}
    for role in ("observation", "reference"):
        filters = cfg_get(cfg, "selection." + role)
        if not isinstance(filters, dict) or not filters:
            raise ValueError("selection.%s must map obs column names to lists of labels" % role)
        mask = np.ones(len(obs), dtype=bool)
        for column, labels in filters.items():
            if column not in obs:
                raise ValueError("selection.%s: obs column is missing: %s" % (role, column))
            if not isinstance(labels, list) or not labels or any(x is None for x in labels):
                raise ValueError("selection.%s.%s must be a nonempty list of labels" % (role, column))
            values = obs[column].astype("string")
            requested = [str(x) for x in labels]
            missing = set(requested) - set(values.dropna())
            if missing:
                raise ValueError("selection.%s.%s: labels absent from obs: %s" % (role, column, sorted(missing)))
            mask &= values.isin(requested).to_numpy(dtype=bool)
        if not mask.any():
            raise ValueError("selection.%s matches no cells/spots after combining filters" % role)
        masks[role] = mask
        audit[role] = dict(filters=filters, n_selected=int(mask.sum()))
    if (masks["observation"] & masks["reference"]).any():
        raise ValueError("Observation and reference selections overlap on %d cells/spots" % int(
            (masks["observation"] & masks["reference"]).sum()))
    audit["n_unselected"] = int((~(masks["observation"] | masks["reference"])).sum())
    return masks["observation"], masks["reference"], audit


def read_fraction(obs, column, default=np.nan):
    if not column:
        return np.full(len(obs), default, dtype=float)
    if column not in obs:
        raise ValueError("Configured fraction column is missing: %s" % column)
    values = pd.to_numeric(obs[column], errors="raise").to_numpy(dtype=float, na_value=np.nan)
    if np.any(np.isinf(values) | (values < 0) | (values > 1)):
        raise ValueError("%s must contain fractions in [0, 1], or missing values" % column)
    return values


def normal_annotations(obs, major, cfg):
    normal = np.isin(major, cfg_get(cfg, "celltype.normal_types", []))
    column = cfg_get(cfg, "obs.normal_col")
    if column:
        if column not in obs:
            raise ValueError("Configured normal annotation column is missing: %s" % column)
        values = obs[column].astype("string").str.lower()
        valid = values.isna() | values.isin(["true", "false", "1", "0"])
        if not valid.all():
            raise ValueError("%s must be boolean or 0/1; normal status is never inferred from differentiation" % column)
        normal |= values.isin(["true", "1"]).to_numpy()
    return normal


def spatial_context(xy, cfg, platform, spatial_unit):
    xy = np.asarray(xy, float)
    if not np.isfinite(xy).all():
        raise ValueError("Spatial coordinates must be finite")
    unit = cfg_get(cfg, "spatial.coordinate_unit", "unknown")
    if unit not in ("um", "pixel", "unknown"):
        raise ValueError("spatial.coordinate_unit must be um, pixel, or unknown")
    scale = 1.0
    if unit == "pixel":
        scale = cfg_get(cfg, "spatial.microns_per_unit")
        if scale is None or not np.isfinite(float(scale)) or float(scale) <= 0:
            raise ValueError("Pixel coordinates require a positive spatial.microns_per_unit")
        scale = float(scale)
    return xy * scale, dict(platform=platform, spatial_unit=spatial_unit,
                           coordinate_unit="um" if unit != "unknown" else "unknown",
                           microns_per_input_unit=scale if unit != "unknown" else None)


def neighborhood_settings(context, cfg):
    if context.get("coordinate_unit") != "um":
        return None, "unknown_coordinate_units"
    platform = context.get("platform", "unknown")
    radii = cfg_get(cfg, "tme.ring_radii")
    if radii is None:
        radii = cfg_get(cfg, "tme.ring_radii_by_platform", {}).get(platform)
    if radii is None:
        return None, "missing_platform_radii"
    radii = np.asarray(radii, float)
    if len(radii) == 0 or not np.isfinite(radii).all() or radii[0] <= 0 or np.any(np.diff(radii) <= 0):
        raise ValueError("TME radii must be finite, positive and strictly increasing")
    mode = "spot_neighborhood" if context.get("spatial_unit") == "spot" else "cell_neighborhood"
    if mode == "spot_neighborhood":
        spacing = cfg_get(cfg, "spatial.spot_spacing_um")
        if spacing is None and platform == "visium":
            spacing = 100.0  # classic Visium only, not Visium HD
        if spacing is not None and radii[0] < float(spacing):
            raise ValueError("The first spot neighborhood radius is below spot center spacing")
    return radii.tolist(), mode


def add_cnv_evidence(frame, references, cfg):
    """Keep raw significance while optionally scaling effect by cell fraction.

    Scaling both a signal and its uncertainty cannot improve significance. The
    z gate therefore always uses the observed signal and reference dispersion.
    """
    out = frame.copy()
    get = lambda key, default=None: cfg_get(cfg, key, default)
    mode = get("purity.cnv_mode", "none")
    if mode not in ("none", "linear_proxy"):
        raise ValueError("purity.cnv_mode must be none or linear_proxy")
    p = numeric(out, "tumor_fraction")
    floor = float(get("purity.min_fraction", 0.2))
    high = float(get("purity.unmixed_fraction", 0.9))
    normal = numeric(out, "normal_fraction", 0) >= float(get("classification.normal_fraction_thr", 0.8))
    purity_ok = normal | ((p >= floor) & ((p >= high) | (mode == "linear_proxy")))
    min_ref = int(get("cnv.min_reference_units", 5))
    enough_ref = np.isfinite(numeric(references, "chr9p21_cnv_pre")).sum() >= min_ref
    sigma_floor = float(get("cnv.reference_sd_floor", 0.005))
    effects, zscores = {}, {}
    for region in ("chr9p21", "chr9p", "chr9q", "chr9p_flank"):
        col = region + "_cnv_pre"
        vals = numeric(out, col + "_median") if col + "_median" in out else numeric(out, col)
        ref = numeric(references, col)
        ref = ref[np.isfinite(ref)]
        mu = float(ref.mean()) if len(ref) else np.nan
        sd = max(float(ref.std(ddof=0)), sigma_floor) if len(ref) else np.nan
        effect = vals / mu if mu > 0 else vals * np.nan
        if mode == "linear_proxy":
            effect = effect.where(normal, 1 + (effect - 1) / p.where(p >= floor))
        if region + "_unit_median_call" in out:
            # Correct each unit before aggregating clones with varying purity.
            effect = numeric(out, region + "_unit_median_call")
        effects[region] = effect
        zscores[region] = (vals - mu) / sd
        out[region + "_cnv_call"] = effect
        out[region + "_z_observed"] = zscores[region]
    target, parm, qarm = (effects[r] for r in ("chr9p21", "chr9p", "chr9q"))
    ct = float(get("classification.cnv_thr", 0.93))
    zt = float(get("classification.z_ref_thr", -1.5))
    at = float(get("classification.arm_cnv_thr", ct))
    p_loss = (parm <= at) & (zscores["chr9p"] <= zt)
    q_loss = (qarm <= at) & (zscores["chr9q"] <= zt)
    flank = effects["chr9p_flank"]
    contrast = target - flank
    focal = ((contrast <= float(get("classification.focal_delta_thr", -0.05)))
             & (numeric(out, "n_flank_genes", 0) >= int(get("cnv.min_flank_genes", 3))))
    hmm = numeric(out, "hmm_9p21_loss_frac") >= float(get("classification.hmm_thr", 0.3))
    evaluable = (purity_ok & enough_ref & np.isfinite(target) & np.isfinite(zscores["chr9p21"])
                 & (numeric(out, "n_target_genes", 0) >= int(get("cnv.min_target_genes", 3))))
    if "pre_denoise_available" in out:
        evaluable &= out["pre_denoise_available"].fillna(False).astype(bool)
    loss = evaluable & (target <= ct) & (zscores["chr9p21"] <= zt) & (hmm | focal | p_loss)
    out["cnv_evaluable"] = evaluable
    out["cnv_no_loss_detected"] = evaluable & (target > ct) & (zscores["chr9p21"] > zt)
    out["dna_9p21_loss"] = loss
    out["cnv_purity_model"] = mode
    out["target_minus_9p_flank"] = contrast
    out["cnv_scope"] = np.select([loss & focal, loss & p_loss & q_loss, loss & p_loss, loss],
                                  ["focal_like", "whole_chr9_like", "arm_9p_like", "unresolved"], default="unresolved")
    out["cnv_support"] = [";".join(name for name, hit in zip(
        ("HMM", "local_flank_contrast", "broad_9p"), hits) if hit)
        for hits in zip(hmm, focal, p_loss)]
    return out


def pseudobulk(frame, gene):
    counts = numeric(frame, gene + "_counts")
    totals = numeric(frame, "total_counts")
    good = counts.notna() & totals.notna() & (totals > 0)
    if not good.any():
        return np.nan, 0.0
    return 1e4 * counts[good].sum() / totals[good].sum(), float(counts[good].sum())


def add_expression_evidence(clones, observations, references, genes, cfg):
    """Prefer annotated normals and the user-supplied references.

    The whole-tumor expression median is deliberately absent from this list.
    Reference-lineage fallback is flagged because expression can differ by lineage.
    """
    out = clones.copy()
    get = lambda key, default=None: cfg_get(cfg, key, default)
    normals = observations[(numeric(observations, "normal_fraction", 0) >= float(get("classification.normal_fraction_thr", 0.8)))
                           & observations["cnv_no_loss_detected"]]
    neutral = observations[observations["cnv_no_loss_detected"]
                           & (numeric(observations, "normal_fraction", 0) == 0)
                           & (numeric(observations, "tumor_rna_fraction") >= float(get("purity.unmixed_fraction", 0.9)))]
    q = numeric(out, "tumor_rna_fraction")
    mode = get("purity.rna_mode", "none")
    if mode not in ("none", "linear_mixture"):
        raise ValueError("purity.rna_mode must be none or linear_mixture")
    rna_ok = (q >= float(get("purity.min_fraction", 0.2))) & (
        (q >= float(get("purity.unmixed_fraction", 0.9))) | (mode == "linear_mixture"))
    out["rna_evaluable"] = rna_ok
    out["rna_purity_model"] = mode
    for gene in genes:
        records = []
        for _, clone in out.iterrows():
            roi = clone["roi_id"]
            pools = [("roi_annotated_normal", normals[normals["roi_id"] == roi]),
                     ("sample_annotated_normal", normals)]
            if get("expression.allow_reference_fallback", True):
                suffix = "matched" if get("reference.lineage_matched", False) else "unmatched"
                pools += [("roi_reference_" + suffix, references[references["roi_id"] == roi]),
                          ("sample_reference_" + suffix, references)]
            if get("expression.use_cnv_neutral_observations", False):
                pool = neutral[neutral.get("clone_id", pd.Series("", index=neutral.index)) != clone["clone_id"]]
                pools += [("roi_cnv_neutral_observation", pool[pool["roi_id"] == roi]),
                          ("sample_cnv_neutral_observation", pool)]
            baseline, source = np.nan, "unavailable"
            for name, pool in pools:
                cp, count = pseudobulk(pool, gene)
                if (len(pool) >= int(get("expression.min_baseline_units", 3))
                        and count >= float(get("expression.min_baseline_counts", 10)) and np.isfinite(cp) and cp > 0):
                    baseline, source = cp, name
                    break
            # The mixture background need not equal the tumor-lineage baseline.
            background, bg_counts = pseudobulk(references[references["roi_id"] == roi], gene)
            if bg_counts < float(get("expression.min_baseline_counts", 10)):
                background, bg_counts = pseudobulk(references, gene)
            if bg_counts < float(get("expression.min_baseline_counts", 10)):
                background = np.nan
            expr = clone.get(gene + "_cp10k", np.nan)
            frac = clone.get("tumor_rna_fraction", np.nan)
            ratio = expr / baseline if np.isfinite(baseline) else np.nan
            unclipped = ratio
            if mode == "linear_mixture" and np.isfinite(frac) and frac < float(get("purity.unmixed_fraction", 0.9)):
                unclipped = ((expr - (1 - frac) * background) / frac / baseline
                             if frac >= float(get("purity.min_fraction", 0.2)) and np.isfinite(baseline) else np.nan)
                ratio = max(0.0, unclipped) if np.isfinite(unclipped) else np.nan
            records.append((baseline, source, background, ratio, unclipped))
        for j, suffix in enumerate(("baseline_cp10k", "baseline_source", "background_cp10k", "ratio_call", "ratio_unclipped")):
            out[gene + "_" + suffix] = [r[j] for r in records]
    return out


def assign_layers(frame, cfg, mtap="MTAP", cdks=("CDKN2A", "CDKN2B")):
    """Four biological quadrants; unavailable evidence remains a separate QC state."""
    out = frame.copy()
    mt = numeric(out, mtap + "_ratio_call")
    cdk = pd.concat([numeric(out, g + "_ratio_call") for g in cdks], axis=1)
    mt_low = mt <= float(cfg_get(cfg, "classification.mtap_ratio_thr", 0.35))
    cdk_low = (cdk <= float(cfg_get(cfg, "classification.cdk_ratio_thr", 0.35))).any(axis=1)
    dna = out["dna_9p21_loss"].fillna(False)
    rna = out["rna_evaluable"].fillna(False)
    neutral = out["cnv_no_loss_detected"].fillna(False)
    annotated = numeric(out, "normal_fraction", 0) >= float(cfg_get(cfg, "classification.normal_fraction_thr", 0.8))
    rna_known = rna & np.isfinite(mt)
    dna_known = dna | neutral
    classified = dna_known & rna_known
    out["layer"] = np.select([classified & dna & mt_low, classified & dna & ~mt_low,
                               classified & neutral & mt_low, classified & neutral & ~mt_low],
                              LAYER_ORDER, default=UNCLASSIFIED)
    # Nullable evidence axes keep unknown distinct from intact.
    out["DNA_9p21_loss"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out.loc[dna_known, "DNA_9p21_loss"] = dna[dna_known]
    out["RNA_MTAP_depleted"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out.loc[rna_known, "RNA_MTAP_depleted"] = mt_low[rna_known]
    out["call_status"] = np.where(classified, "Classified", "Insufficient_evidence")
    out["MTAP_low"] = out["RNA_MTAP_depleted"]
    out["CDK_low"] = cdk_low & rna
    out["normal_annotation_cnv_conflict"] = annotated & dna
    out["dosage_interpretation"] = "not_established_by_spatial_RNA"
    out["call_reason"] = np.select(
        [annotated & dna, ~out["cnv_evaluable"], ~rna, ~np.isfinite(mt), ~dna_known],
        ["normal_annotation_conflicts_with_CNV", "CNV_or_cell_fraction_insufficient", "RNA_fraction_insufficient",
         "expression_baseline_or_gene_unavailable", "discordant_or_borderline_evidence"], default="evaluable")
    out["reference_lineage_fallback"] = False
    for gene in [mtap]:
        if gene + "_baseline_source" in out:
            out["reference_lineage_fallback"] |= out[gene + "_baseline_source"].str.contains("unmatched", na=False)
    out["confidence"] = np.select(
        [~classified, out["normal_annotation_cnv_conflict"], out["reference_lineage_fallback"],
         (out["cnv_purity_model"] != "none") | (out["rna_purity_model"] != "none")],
        ["unresolved", "annotation_conflict", "unmatched_baseline", "mixture_model_dependent"],
        default="dual_evidence")
    return out
