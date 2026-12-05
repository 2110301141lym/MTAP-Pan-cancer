# Spatial 9p21/MTAP CNV inference and four-quadrant clone classification

A configuration-driven Xenium/Visium batch workflow. You select the epithelial
regions to analyse and supply reference cells/spots using labels already stored
in `AnnData.obs`. The pipeline does not discover references or infer reference
status from epithelial/non-epithelial identity.

The primary classification is **9p21 CNV loss × MTAP RNA depletion**. CDKN2A/B
expression and CNV summaries remain auxiliary evidence.

## Define observation regions and references

Start with `configs/default_config.yaml`, then supply your own configuration:

```yaml
gene_order_path: data/gene_order_hg38.tsv

selection:
  observation:
    celltype: [Epithelial cells]
    region: [Tumor_ROI_1, Tumor_ROI_2]
  reference:
    cnv_role: [Reference]

obs:
  celltype_col: celltype  # optional metadata; does not select roles
  roi_col: core_id       # optional: grouping for aggregation and clone analysis

spatial:
  coordinate_unit: um    # specify only after verifying the coordinates
```

This selects epithelial cells in the two named regions for CNV inference, and
independently selects the provided references through `obs['cnv_role']`.
References may come from different regions and may have the same cell type as
observations. Other epithelial regions are excluded from the inference input.

Both roles can also use a single annotation column:

```yaml
selection:
  observation:
    cnv_label: [Epi_ROI_1, Epi_ROI_2]
  reference:
    cnv_label: [Ref]
```

Rules:

- Column filters within a role are combined with **AND**; labels within one list
  are combined with **OR**. Selection uses the original `obs` labels, before any
  optional cell-type remapping.
- Both selectors are required. Missing columns, absent requested labels, empty
  selections, and observation/reference overlap are errors.
- `celltype.ref_group_map` only names groups within the provided reference set;
  it cannot recruit additional references. Cell-type metadata are optional.
- ROI assignment, count QC, metacell QC and configured reference downsampling
  still apply. If FOV polygons are supplied, they restrict both roles; include
  the reference regions in the polygons. No substitute references are selected
  when the provided references fail QC.
- `inputs/selection_audit.json` records the filters and counts before and after
  QC. `inputs/cell_to_metacell.csv.gz` records selection roles and retained units.
  Source h5ad files are read-only.

Examples are provided in `configs/epithelial.example.yaml` and
`configs/non_epithelial_visium.example.yaml`. Replace their example column names
and labels with your annotations. The same explicit-selection interface also
supports a non-epithelial tumor lineage when needed.

## Four biological classes

| 9p21 CNV loss | MTAP RNA depletion | Class | Interpretation |
| :---: | :---: | :--- | :--- |
| Yes | Yes | `9p21_MTAP_CoDel` | Core group with concordant CNV-loss and MTAP-depletion evidence |
| Yes | No | `9p21_Loss_MTAP_Intact` | 9p21 loss with retained MTAP expression |
| No | Yes | `MTAP_Low_NoCNV` | MTAP depletion without a detected 9p21 CNV loss |
| No | No | `9p21_MTAP_Intact` | Intact control group under the configured detection criteria |

CDKN2A/B expression, differentiated-epithelial fractions, and absolute CDKN2A
CP10k values do **not** determine the primary class. A depleted CDKN2A/B signal
can support interpretation of a clone but cannot veto a `9p21_MTAP_CoDel` call.

The CSV exports nullable `DNA_9p21_loss` and `RNA_MTAP_depleted` axes. Here the
DNA axis means **RNA-inferred CNV evidence**, not direct DNA measurement.
Missing genes, unavailable expression baselines, insufficient coverage, unknown
spot purity or borderline CNV evidence produce `call_status=Insufficient_evidence`
and `layer=Unclassified`. This is a QC state, not a fifth biological class, and
is excluded from the intact control group. Plots show these units in grey.

`confidence`, `call_reason`, baseline-source fields, and purity-model fields
identify limitations of each call. `CoDel` is an operational dual-evidence label;
spatial RNA alone does not establish homozygous DNA deletion. Likewise,
`9p21_Loss_MTAP_Intact` is compatible with several events, including broad loss
or an MTAP-sparing focal event, without proving their mechanism.

## CNV and expression evidence

Within each ROI, observation units are clustered by autosomal-arm profiles using
Ward clustering, silhouette and spatial-neighbor consistency. References do not
participate in tumor clone construction.

Default CNV loss requires:

1. A reference-normalized pre-denoise target CNV proxy at or below `0.93`.
2. An observed reference-standardized z-score at or below `-1.5`.
3. Corroboration by HMM loss, target-versus-same-arm-flank contrast, or broad 9p
   loss with reference-standardized arm evidence.

`cnv_scope` separates `focal_like`, `arm_9p_like`, `whole_chr9_like` and unresolved
patterns. The local flank excludes genes inside the target interval. The old
`chr9p21 - chr9q` difference is descriptive only, so whole-chromosome loss does
not require a nonzero p/q contrast. These patterns do not establish absolute
copy-number dosage. Missing pre-denoise objects invalidate calling; missing HMM
objects yield unavailable HMM evidence rather than fabricated states.

MTAP depletion uses clone pseudobulk CP10k relative to an auditable baseline,
with a default ratio threshold of `0.35`. Baseline priority is annotated normal
observations without detected CNV loss, then your provided references, preferring
ROI-local references before sample-wide references. Each baseline must satisfy
minimum unit and gene-count support. `reference.lineage_matched` records whether
your supplied references are of the matched benign lineage; unmatched baselines
are flagged because normal expression can differ between lineages.

The global epithelial/tumor expression median is never a required denominator.
Thus an entirely MTAP-depleted tumor is not forced to compare against its own
low expression. An optional CNV-neutral-observation fallback is disabled by
default and excludes the clone being evaluated. There is no universal absolute
CDKN2A CP10k threshold across panels or cancer types.

All thresholds are starting values, not pan-cancer calibrations. Use per-sample
configurations and appropriate controls for each tissue/panel/platform.

## Mixed Visium spots and spatial scale

Single-cell metacells assume selected cells are pure unless fractions are
provided. Spots receive **no default tumor-fraction assumption**. For mixed spots,
provide separate columns:

```yaml
obs:
  tumor_fraction_col: tumor_cell_fraction
  tumor_rna_fraction_col: tumor_rna_fraction
purity:
  cnv_mode: linear_proxy
  rna_mode: linear_mixture
```

These are explicit, optional sensitivity models:

- CNV proxy: `1 + (reference-normalized observed proxy - 1) / tumor_cell_fraction`.
  The observed reference z gate is retained; dividing a signal by purity does not
  create statistical significance. An inferCNV proxy is not a calibrated DNA
  copy number, and its linear-mixture behavior requires validation.
- RNA: `(observed_CP10k - (1 - q) * background_CP10k) / q`, divided by the
  expression baseline, where `q` is the **tumor RNA fraction**. Background and
  tumor-lineage baseline are separate quantities. The RNA fraction must refer
  to the same assay/normalization denominator. A cell fraction is never silently
  substituted for an RNA fraction. Unclipped ratios are retained for auditing.

Both models default to `none`. Fractions below `0.20`, unknown spot fractions,
or mixed spots without the applicable model remain unresolved. The default
unmixed-fraction threshold is `0.90`; both boundaries are configurable.

Physical neighborhoods require verified micrometre coordinates. Set
`spatial.coordinate_unit: um`, or `pixel` with a positive
`spatial.microns_per_unit`. `unknown` disables physical-distance analysis and
records the reason in `validation/neighborhood_manifest.json`.

Default radii are `[30, 80, 150]` micrometres for Xenium and `[125, 225, 350]` for
classic Visium. Visium outputs describe **spot-center neighborhoods** and
fractions of annotated spots, not single-cell counts or cell-type proportions
inside mixed spots. Classic Visium has 55-micrometre spots on 100-micrometre
center spacing ([10x technical note](https://cdn.10xgenomics.com/image/upload/v1722285090/support/documents/CG000686_VisiumHDSpatialGeneExpressionPerformance_TechnicalNote_RevA.pdf)).
These settings are not Visium HD settings. Override radii/spacing for other
layouts. Clone tables expose `count_unit` to distinguish cells from spots;
legacy `n_cells`/`frac_epi_cells_*` columns remain compatibility aliases.

## Installation and inputs

```bash
conda env create -f environment.yml
conda activate spatialinfercnv-9p21
```

Install `infercnv` and `SpatialInferCNV` into the same R environment, then verify
`library(infercnv)` and `library(SpatialInferCNV)`. See the
[inferCNV documentation](https://github.com/broadinstitute/inferCNV/wiki/Running-InferCNV)
and [SpatialInferCNV repository](https://github.com/aerickso/SpatialInferCNV).

The manifest columns are `sample_id`, `h5ad_path`, optional `celltype_csv`,
optional `fov_polygon_csv`, `platform` (`xenium` or classic `visium`),
`spatial_unit` (`metacell` or `spot`), optional `counts_layer`, and optional
`config_path`. Raw counts come from the requested layer or `adata.X`.
`config_path` is a per-sample YAML override resolved relative to the manifest.
Other input paths are resolved relative to the working directory. Effective
configuration is saved under each sample's `run_metadata/effective_config.yaml`.

Supply one human GRCh38 coordinate source: `gene_order_path` (headerless TSV:
gene, chromosome, start, end) or `gtf_path`. Only chr1-chr22 are retained. The
caller targets chr9p21; the default interval is 21,000,000-22,500,000 on chr9.

A project-local `--tmp-dir` is required. The pipeline rejects `/tmp` and its
subdirectories, and routes Python/R scratch storage and plotting caches under
the chosen directory.

## Run and outputs

```bash
python run_batch.py --samples samples.csv --config my_config.yaml \
  --stages 1,2,3,4 --out-dir results --tmp-dir ./tmp --threads 8

# Command inspection
python run_batch.py --samples samples.csv --config my_config.yaml \
  --out-dir results_dry --tmp-dir ./tmp --dry-run

# Resume only with the same effective configuration
python run_batch.py --samples samples.csv --config my_config.yaml \
  --out-dir results --tmp-dir ./tmp --resume
```

The four stages are input preparation, inferCNV inference/extraction, clone
calling/validation, and plotting. Outputs include:

- `inputs/`: counts, gene order, annotations, metadata, selection audit and platform
  provenance.
- `infercnv/extracted/`: pre-denoise/denoised/HMM matrices, arm profiles, target
  coverage, per-unit summaries, subtree information and R package provenance.
- `clonal_analysis/`: clone calls, unit assignments and ROI summaries.
- `validation/`: a 45-combination sensitivity grid using the same calling rules,
  per-clone class stability, expression-residual and cis-gene tests, neighborhood
  results, pathway scores and within-ROI comparisons. Expression baselines stay
  fixed while calling thresholds vary in the sensitivity grid.
- `figures/`: dual-evidence scatter plots and genome-wide heatmaps. Cohort CSVs,
  cohort figures and `batch_run_summary.csv` are written at the output root.

## Validation and migration

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python tests/smoke_test.py
```

Regression scenarios cover explicit obs selection, overlapping roles, truncal
loss, all four quadrants, missing evidence, purity dilution, whole-chromosome
loss, focal/arm patterns, coordinate conversion and R arm-matrix orientation.
The smoke test exercises Stages 1/3/4, cohort aggregation, resume and dry-run,
using **simulated Stage-2 outputs**. R syntax/extraction checks do not replace a
real inferCNV run or validation against independent DNA/MTAP measurements.

Schema v2 replaces the old six classes with the four named quadrants and a
separate unclassified QC state. Add both `selection` mappings and rerun into a
fresh output directory. Old Stage-1 outputs lack the required selection/purity
provenance and cannot be resumed as v2 inputs. Changed effective configurations
are rejected by `--resume`. Do not combine old classifications with new cohort
outputs. Explicit old CDKN2A absolute calling thresholds must be removed.

## References and license

Erickson et al. *Spatially resolved clonal copy number alterations in benign and
malignant tissue*. Nature 608, 360-367 (2022).
[Paper](https://www.nature.com/articles/s41586-022-05023-2).

The workflow is for research use. RNA-derived inferred CNV and co-depletion
labels require orthogonal evidence for absolute DNA dosage or mechanistic claims.
Released under the [MIT License](LICENSE).
