"""Regression scenarios for lineage, truncal loss, dilution and physical scale.

Run: python -m unittest discover -s tests -p 'test_*.py' -v
"""
from __future__ import annotations

import importlib.util
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import common
import pan_cancer as pc


def references():
    return pd.DataFrame([dict(roi_id="r1", total_counts=10000,
                             MTAP_counts=100, CDKN2A_counts=100, CDKN2B_counts=100,
                             chr9p21_cnv_pre=1., chr9p_cnv_pre=1., chr9q_cnv_pre=1.,
                             chr9p_flank_cnv_pre=1.) for _ in range(6)])


def clone(**values):
    row = dict(roi_id="r1", clone_id="r1_c1", n_target_genes=3, n_flank_genes=5,
               total_counts=10000., tumor_fraction=1., tumor_rna_fraction=1., normal_fraction=0.,
               chr9p21_cnv_pre=.85, chr9p_cnv_pre=.85, chr9q_cnv_pre=1., chr9p_flank_cnv_pre=.85,
               hmm_9p21_loss_frac=.8, MTAP_cp10k=10., CDKN2A_cp10k=10., CDKN2B_cp10k=10.,
               MTAP_counts=10., CDKN2A_counts=10., CDKN2B_counts=10.)
    row.update(values)
    return pd.DataFrame([row])


class PanCancerScenarios(unittest.TestCase):
    def setUp(self):
        self.cfg = common.load_config(ROOT / "configs/default_config.yaml")
        self.ref = references()

    def assess(self, data, observations=None):
        assessed = pc.add_cnv_evidence(data, self.ref, self.cfg)
        obs = assessed if observations is None else pc.add_cnv_evidence(observations, self.ref, self.cfg)
        assessed = pc.add_expression_evidence(assessed, obs, self.ref, ["MTAP", "CDKN2A", "CDKN2B"], self.cfg)
        return pc.assign_layers(assessed, self.cfg).iloc[0]

    def test_roles_are_explicit_obs_labels_not_epithelial_exclusion(self):
        obs = pd.DataFrame({"celltype": ["Epithelial", "Epithelial", "Fibroblasts", "Epithelial"],
                            "region": ["tumor", "benign", "tumor", "other"],
                            "cnv_role": ["Observe", "Reference", "Ignore", "Ignore"]})
        self.cfg["selection"] = {"observation": {"celltype": ["Epithelial"], "region": ["tumor"]},
                                 "reference": {"cnv_role": ["Reference"]}}
        selected, ref, audit = pc.select_obs_labels(obs, self.cfg)
        self.assertEqual(selected.tolist(), [True, False, False, False])
        self.assertEqual(ref.tolist(), [False, True, False, False])
        self.assertEqual(audit["n_unselected"], 2)
        self.assertEqual(self.cfg["decontam"]["markers"], [])
        self.cfg["selection"]["reference"] = {"celltype": ["Epithelial"]}
        with self.assertRaisesRegex(ValueError, "overlap"):
            pc.select_obs_labels(obs, self.cfg)

    def test_invalid_selection_never_silently_chooses_other_references(self):
        obs = pd.DataFrame({"role": ["Observe", "Reference"]})
        for selection in ({"observation": {}, "reference": {"role": ["Reference"]}},
                          {"observation": {"missing": ["Observe"]}, "reference": {"role": ["Reference"]}},
                          {"observation": {"role": ["Observe"]}, "reference": {"role": ["Ref_typo"]}}):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                pc.select_obs_labels(obs, {"selection": selection})

    def test_truncal_loss_does_not_use_depleted_tumor_baseline(self):
        data = pd.concat([clone(), clone(clone_id="r1_c2")], ignore_index=True)
        data["MTAP_ratio_vs_epi_med"] = 1.
        result = self.assess(data)
        self.assertEqual(result.layer, "9p21_MTAP_CoDel")
        self.assertAlmostEqual(result.MTAP_ratio_call, .1)
        self.assertIn("reference_unmatched", result.MTAP_baseline_source)
        self.assertTrue(result.reference_lineage_fallback)

    def test_known_dilution_requires_separate_opt_in_models(self):
        data = clone(tumor_fraction=.3, tumor_rna_fraction=.3, chr9p21_cnv_pre=.955,
                     chr9p_cnv_pre=.955, chr9p_flank_cnv_pre=.955,
                     MTAP_cp10k=73., CDKN2A_cp10k=73., CDKN2B_cp10k=73.)
        self.assertEqual(self.assess(data).layer, pc.UNCLASSIFIED)
        self.cfg["purity"].update(cnv_mode="linear_proxy", rna_mode="linear_mixture")
        result = self.assess(data)
        self.assertEqual(result.layer, "9p21_MTAP_CoDel")
        self.assertAlmostEqual(result.chr9p21_cnv_call, .85)
        self.assertAlmostEqual(result.MTAP_ratio_call, .1)
        self.assertAlmostEqual(result.chr9p21_z_observed, -9.)

    def test_cell_fraction_never_substitutes_for_rna_fraction(self):
        self.cfg["purity"].update(cnv_mode="linear_proxy", rna_mode="linear_mixture")
        result = self.assess(clone(tumor_fraction=.4, tumor_rna_fraction=np.nan))
        self.assertEqual(result.layer, pc.UNCLASSIFIED)
        self.assertTrue(result.DNA_9p21_loss)
        self.assertTrue(pd.isna(result.RNA_MTAP_depleted))
        self.assertEqual(result.call_reason, "RNA_fraction_insufficient")

    def test_clone_effect_aggregates_unit_corrections_before_purity_averaging(self):
        self.cfg["purity"]["cnv_mode"] = "linear_proxy"
        unit_data = pd.concat([clone(tumor_fraction=p, chr9p21_cnv_pre=1 + p * (.85 - 1))
                               for p in (.2, .5, .8)], ignore_index=True)
        units = pc.add_cnv_evidence(unit_data, self.ref, self.cfg)
        data = clone(tumor_fraction=.65, chr9p21_cnv_pre=.925,
                     chr9p21_unit_median_call=float(units.chr9p21_cnv_call.median()))
        self.assertAlmostEqual(pc.add_cnv_evidence(data, self.ref, self.cfg).iloc[0].chr9p21_cnv_call, .85)

    def test_reference_support_counts_only_finite_target_measurements(self):
        self.ref.loc[1:, "chr9p21_cnv_pre"] = np.nan
        result = self.assess(clone())
        self.assertEqual(result.layer, pc.UNCLASSIFIED)
        self.assertFalse(result.cnv_evaluable)

    def test_very_low_purity_and_missing_purity_are_unresolved(self):
        self.cfg["purity"].update(cnv_mode="linear_proxy", rna_mode="linear_mixture")
        for p in (.01, np.nan):
            with self.subTest(p=p):
                result = self.assess(clone(tumor_fraction=p, tumor_rna_fraction=p))
                self.assertEqual(result.layer, pc.UNCLASSIFIED)

    def test_rna_mixture_uses_background_separately_from_lineage_baseline(self):
        self.cfg["purity"].update(rna_mode="linear_mixture")
        normals = pd.concat([clone(clone_id="normal", normal_fraction=1., MTAP_counts=200.,
                                   CDKN2A_counts=200., CDKN2B_counts=200.,
                                   chr9p21_cnv_pre=1., chr9p_cnv_pre=1., chr9p_flank_cnv_pre=1.,
                                   hmm_9p21_loss_frac=0.)] * 3, ignore_index=True)
        result = self.assess(clone(tumor_rna_fraction=.5, MTAP_cp10k=60.), normals)
        self.assertEqual(result.MTAP_baseline_source, "roi_annotated_normal")
        self.assertAlmostEqual(result.MTAP_ratio_call, .1)  # (60 - .5*100)/.5/200

    def test_whole_chr9_loss_does_not_require_p_minus_q_contrast(self):
        result = self.assess(clone(chr9q_cnv_pre=.85, hmm_9p21_loss_frac=0.))
        self.assertTrue(result.dna_9p21_loss)
        self.assertEqual(result.cnv_scope, "whole_chr9_like")
        self.assertEqual(result.dosage_interpretation, "not_established_by_spatial_RNA")

    def test_arm_and_focal_like_events_are_separate_without_dosage_claims(self):
        arm = self.assess(clone(hmm_9p21_loss_frac=0.))
        focal = self.assess(clone(chr9p_cnv_pre=1., chr9p_flank_cnv_pre=1., hmm_9p21_loss_frac=0.))
        self.assertEqual(arm.cnv_scope, "arm_9p_like")
        self.assertEqual(focal.cnv_scope, "focal_like")

    def test_cdkn2a_is_auxiliary_and_never_changes_primary_quadrant(self):
        result = self.assess(clone(MTAP_cp10k=100., CDKN2A_cp10k=10., CDKN2B_cp10k=100.))
        self.assertEqual(result.layer, "9p21_Loss_MTAP_Intact")
        self.assertGreater(result.CDKN2A_cp10k, .15)
        self.ref["CDKN2A_counts"] = .1
        self.cfg["expression"]["min_baseline_counts"] = 0
        result = self.assess(clone(MTAP_cp10k=100., CDKN2A_cp10k=.1, CDKN2B_cp10k=100.))
        self.assertEqual(result.layer, "9p21_Loss_MTAP_Intact")

    def test_exact_four_quadrants_without_cdkn2_expression_requirement(self):
        for loss in (False, True):
            for low in (False, True):
                data = clone(chr9p21_cnv_pre=.85 if loss else 1., chr9p_cnv_pre=.85 if loss else 1.,
                             chr9p_flank_cnv_pre=.85 if loss else 1., hmm_9p21_loss_frac=.8 if loss else 0.,
                             MTAP_cp10k=10. if low else 100., CDKN2A_cp10k=np.nan, CDKN2B_cp10k=np.nan)
                expected = {(True, True): "9p21_MTAP_CoDel", (True, False): "9p21_Loss_MTAP_Intact",
                            (False, True): "MTAP_Low_NoCNV", (False, False): "9p21_MTAP_Intact"}[loss, low]
                with self.subTest(loss=loss, low=low):
                    result = self.assess(data)
                    self.assertEqual(result.layer, expected)
                    self.assertEqual(result.call_status, "Classified")
                    self.assertEqual(bool(result.DNA_9p21_loss), loss)
                    self.assertEqual(bool(result.RNA_MTAP_depleted), low)

    def test_differentiation_never_infers_normality(self):
        data = clone(chr9p21_cnv_pre=1., chr9p_cnv_pre=1., chr9p_flank_cnv_pre=1.,
                     hmm_9p21_loss_frac=0., MTAP_cp10k=100., CDKN2A_cp10k=100., CDKN2B_cp10k=100.,
                     frac_diff_epi=1., differentiation_score=1.)
        self.assertEqual(self.assess(data).layer, pc.NO_LOSS_LAYER)
        data["normal_fraction"] = 1.
        data["tumor_fraction"] = 0.
        self.assertEqual(self.assess(data).layer, pc.NO_LOSS_LAYER)

    def test_missing_genes_and_missing_predenoise_are_not_negative_calls(self):
        data = clone(chr9p21_cnv_pre=1., chr9p_cnv_pre=1., hmm_9p21_loss_frac=0.,
                     MTAP_cp10k=np.nan, CDKN2A_cp10k=np.nan, CDKN2B_cp10k=np.nan)
        self.assertEqual(self.assess(data).layer, pc.UNCLASSIFIED)
        self.assertEqual(self.assess(clone(n_target_genes=1)).layer, pc.UNCLASSIFIED)
        self.assertEqual(self.assess(clone(pre_denoise_available=False)).layer, pc.UNCLASSIFIED)

    def test_missing_or_low_baseline_is_explicit(self):
        self.ref["MTAP_counts"] = 0.
        result = self.assess(clone())
        self.assertTrue(np.isnan(result.MTAP_ratio_call))
        self.assertEqual(result.MTAP_baseline_source, "unavailable")
        self.assertEqual(result.layer, pc.UNCLASSIFIED)

    def test_fractions_and_external_normal_flags_are_validated(self):
        with self.assertRaises(ValueError):
            pc.read_fraction(pd.DataFrame({"p": [1.2]}), "p")
        with self.assertRaises(ValueError):
            pc.read_fraction(pd.DataFrame({"p": ["20%"]}), "p")
        self.cfg["obs"]["normal_col"] = "normal"
        with self.assertRaises(ValueError):
            pc.normal_annotations(pd.DataFrame({"normal": ["differentiated"]}), ["Tumor"], self.cfg)

    def test_platform_rings_and_coordinate_conversion(self):
        for platform, expected in [("xenium", [30, 80, 150]), ("visium", [125, 225, 350])]:
            context = dict(platform=platform, spatial_unit="spot" if platform == "visium" else "metacell", coordinate_unit="um")
            radii, mode = pc.neighborhood_settings(context, self.cfg)
            self.assertEqual(radii, expected)
        self.cfg["spatial"].update(coordinate_unit="pixel", microns_per_unit=.5)
        xy, context = pc.spatial_context([[200, 0]], self.cfg, "visium", "spot")
        self.assertEqual(xy[0, 0], 100.)
        self.cfg["tme"]["ring_radii"] = [30, 80, 150]
        with self.assertRaisesRegex(ValueError, "spacing"):
            pc.neighborhood_settings(context, self.cfg)
        context["coordinate_unit"] = "unknown"
        self.assertIsNone(pc.neighborhood_settings(context, self.cfg)[0])

    def test_ols_residuals_adjust_covariates_instead_of_falling_back(self):
        if importlib.util.find_spec("statsmodels") is None:
            self.skipTest("statsmodels unavailable")
        spec = importlib.util.spec_from_file_location("stage3", ROOT / "scripts/03_call_9p21_mtap_clones.py")
        stage3 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stage3)
        x = np.arange(20, dtype=float)
        z = stage3.safe_ols_resid(5 * x + np.sin(x), x[:, None])
        self.assertLess(abs(np.corrcoef(x, z)[0, 1]), 1e-10)

    @unittest.skipUnless(shutil.which("Rscript"), "Rscript unavailable")
    def test_r_arm_matrix_keeps_units_and_arms_in_order(self):
        # Extract and evaluate the actual R function without loading inferCNV.
        script = ROOT / "scripts/02_run_spatialinfercnv.R"
        code = """
        exprs <- parse(commandArgs(TRUE)[1]); env <- new.env()
        for (e in exprs) if (is.call(e) && identical(e[[1]], as.name('<-')) &&
                            identical(e[[2]], as.name('arm_matrix'))) eval(e, env)
        env$arms <- c('chr1p', 'chr9p'); env$go <- data.frame(arm=c('chr1p','chr9p','chr9p'))
        env$cmean <- function(M) colMeans(M)
        M <- matrix(c(1,2,4,10,20,40), 3, 2, dimnames=list(NULL,c('a','b')))
        A <- env$arm_matrix(M)
        stopifnot(identical(rownames(A), c('a','b')), identical(colnames(A), env$arms),
                  A['a','chr9p'] == 3, A['b','chr1p'] == 10, A['b','chr9p'] == 30)
        """
        p = subprocess.run([shutil.which("Rscript"), "--vanilla", "-e", code, str(script)], text=True, capture_output=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


@unittest.skipUnless(importlib.util.find_spec("anndata"), "anndata unavailable")
class ObsSelectionIntegration(unittest.TestCase):
    def test_stage1_respects_region_and_reference_labels_and_preserves_input(self):
        import anndata as ad
        import scipy.sparse as sp
        scratch = ROOT.parents[1] / "tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="obs_selection_", dir=scratch) as work:
            work = Path(work)
            obs = pd.DataFrame({"celltype": ["Epithelial"] * 10 + ["Fibroblasts"] * 2,
                                "region": ["Tumor"] * 4 + ["Other"] * 2 + ["Benign"] * 4 + ["Outside"] * 2,
                                "cnv_role": ["Observe"] * 4 + ["Ignore"] * 2 + ["Reference"] * 4 + ["Ignore"] * 2},
                               index=["cell%d" % i for i in range(12)])
            genes = ["MTAP", "CDKN2A", "CDKN2B", "A", "B", "C"]
            a = ad.AnnData(X=sp.csr_matrix(np.full((12, 6), 100, dtype=np.int32)),
                           obs=obs, var=pd.DataFrame(index=genes))
            a.obsm["spatial"] = np.column_stack([np.arange(12) * 100, np.zeros(12)])
            h5ad = work / "input.h5ad"
            a.write_h5ad(h5ad)
            before = hashlib.sha256(h5ad.read_bytes()).hexdigest()
            order = work / "genes.tsv"
            pd.DataFrame([(g, "chr9", 21000000 + i * 10000, 21000100 + i * 10000)
                          for i, g in enumerate(genes)]).to_csv(order, sep="\t", index=False, header=False)
            cfg = common.load_config(ROOT / "configs/default_config.yaml")
            cfg["gene_order_path"] = str(order)
            cfg["selection"] = {"observation": {"celltype": ["Epithelial"], "region": ["Tumor"]},
                                 "reference": {"cnv_role": ["Reference"]}}
            # A grouping map cannot silently recruit additional references.
            cfg["celltype"]["ref_group_map"] = {"Fibroblasts": "Ref_Fibroblasts"}
            cfg["obs"]["celltype_col"] = "celltype"
            cfg["metacell"]["min_observation_units_per_roi"] = 1
            cfg["spatial"]["coordinate_unit"] = "um"
            config = work / "config.yaml"
            config.write_text(common.yaml.safe_dump(cfg))
            out = work / "inputs"
            cmd = [sys.executable, "-B", str(ROOT / "scripts/01_prepare_inputs.py"), "--sample-id", "s",
                   "--h5ad", str(h5ad), "--config", str(config), "--out-dir", str(out),
                   "--tmp-dir", str(work / "tmp"), "--spatial-unit", "spot", "--platform", "visium"]
            p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            cells = pd.read_csv(out / "cell_to_metacell.csv.gz")
            retained = set(cells.loc[cells.metacell_id.notna(), "cell_name"])
            self.assertEqual(retained, {"cell%d" % i for i in [0, 1, 2, 3, 6, 7, 8, 9]})
            meta = pd.read_csv(out / "metacell_metadata.csv")
            self.assertEqual(int(meta.is_reference.sum()), 4)
            self.assertTrue(meta.tumor_fraction.isna().all())
            audit = json.loads((out / "selection_audit.json").read_text())
            self.assertEqual(audit["observation"]["n_selected"], 4)
            self.assertEqual(audit["reference"]["n_selected"], 4)
            self.assertEqual(hashlib.sha256(h5ad.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
