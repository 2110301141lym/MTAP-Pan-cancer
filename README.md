# spatialinfercnv_9p21_mtap_batch

A reproducible, configurable batch pipeline for **spatial single-cell CNV inference**
with a **9p21 / MTAP / CDKN2A / CDKN2B dual-evidence readout**. It wraps
SpatialInferCNV / inferCNV and adds metacell or spot aggregation, clone calling,
six-layer 9p21 classification, validation, and publication-ready figures for both
**Xenium** and **Visium** data.

一个可配置、可复现的空间单细胞 CNV 批处理流程：封装 SpatialInferCNV / inferCNV，
支持 Xenium 与 Visium、metacell 与 spot 两种空间单元，完成 9p21 / MTAP / CDKN2A /
CDKN2B 的双证据分层判读、三类验证与出版级绘图。

---

## Contents / 目录

- [Method overview](#method-overview--方法概览)
- [Installation](#installation--安装)
- [Inputs](#inputs--输入)
- [Running the batch](#running-the-batch--批量运行)
- [Outputs](#outputs--输出)
- [Methodology](#methodology--方法学)
- [Configuration](#configuration--配置)
- [Reproducibility notes](#reproducibility-notes--可复现性说明)
- [Citations](#citations--引用)
- [Disclaimer](#disclaimer--免责声明)
- [License](#license)

---

## Method overview / 方法概览

```
 samples.csv + config.yaml
          |
          v
 +----------------------------+   Stage 1  scripts/01_prepare_inputs.py
 | h5ad -> counts/genes/       |   - resolve obs columns / cell-type CSV
 | barcodes + ROI + celltypes  |   - spatial metacells (KMeans on x,y) or spots
 | + reference groups          |   - decontaminate references (EPCAM/CLDN18)
 +-------------+--------------+   - write inferCNV input bundle
               |
               v
 +----------------------------+   Stage 2  scripts/02_run_spatialinfercnv.R
 | inferCNV + SpatialInferCNV  |   - HMM i6, Leiden subclusters, denoise
 | (HMM i6, denoise)           |   - extract pre/denoised/HMM matrices
 +-------------+--------------+   - 39 autosomal-arm CNV + target-chr genes
               |
               v
 +----------------------------+   Stage 3  scripts/03_call_9p21_mtap_clones.py
 | ROI-wise clone calling      |   - Ward.D2 on 39 arms + purity-matched K
 | + 6-layer dual evidence     |   - pseudobulk CP10k ratios vs diploid refs
 | + 3 validation pillars      |   - CNV + RNA evidence -> 6 layers
 +-------------+--------------+   - sensitivity / cis / TME / pathway checks
               |
               v
 +----------------------------+   Stage 4  scripts/04_plot_cnv_summary.py
 | per-sample + cohort figures |   - dual-evidence scatter
 +----------------------------+   - genome-wide siCNV heatmap (if matrices exist)
                                  - cohort layer composition and CNV trends
```

Every stage is an independent CLI, and `run_batch.py` orchestrates them from a
sample sheet with per-sample timing, status, and resume support.

---

## Installation / 安装

### 1. Conda environment

```bash
conda env create -f environment.yml
conda activate spatialinfercnv-9p21
```

### 2. inferCNV / SpatialInferCNV (R)

The two R analysis packages are not bundled here. Install them into the same R
environment used by `Rscript`:

```r
install.packages("BiocManager")
BiocManager::install("infercnv")
# Install SpatialInferCNV from its distributed source package/bundle, then:
library(SpatialInferCNV)
library(infercnv)
```

Stage 2 also uses `Matrix`, `data.table`, `ape`, and `phylogram` (included in
`environment.yml`).

### 3. Python packages

The Python stages need `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`,
`h5py`, `pyyaml`, `statsmodels`, `anndata`. They are installed by
`environment.yml`; no other Python package is required.

### 4. Temporary directory

All stages write scratch files only into the `--tmp-dir` you provide. The pipeline
**refuses** `/tmp` and `/tmp/*` and exports `TMPDIR/TMP/TEMP` (plus
`MPLCONFIGDIR` for plotting) inside that directory. Use a project-local scratch
path, for example `./tmp`.

---

## Inputs / 输入

### Sample sheet: `configs/samples.example.csv`

| column | required | meaning |
|---|---|---|
| `sample_id` | yes | unique run name; used as the output subdirectory |
| `h5ad_path` | yes | AnnData `.h5ad` with counts (and coordinates) |
| `celltype_csv` | no | CSV with per-cell type; if empty, read from `obs` |
| `fov_polygon_csv` | no | ROI polygon CSV; if empty, use `obs` ROI column or one whole-section ROI |
| `platform` | yes | `xenium` or `visium` |
| `spatial_unit` | yes | `metacell` or `spot` |
| `counts_layer` | no | layer holding counts; empty means `adata.X` |

```csv
sample_id,h5ad_path,celltype_csv,fov_polygon_csv,platform,spatial_unit,counts_layer
sampleA,data/sampleA.h5ad,data/sampleA_celltypes.csv,data/sampleA_fov.csv,xenium,metacell,
sampleB,data/sampleB.h5ad,,,visium,spot,
```

### `h5ad` requirements

- `obs` contains a cell-type column (or pass `celltype_csv`).
- Spatial coordinates are read from `obsm` (default `spatial`) or `obs` columns
  (`obs.x_col` / `obs.y_col` in the config).
- Counts may be a `scipy.sparse` matrix in `X` or in `counts_layer`.
- Optional columns: ROI id (`obs.roi_col`) and spot class (`obs.spot_class_col`).

### Gene order

Provide either:

- `gene_order_path`: a 4-column TSV `gene  chr  start  end` (no header), or
- `gtf_path`: a GTF; genes are parsed once and cached under `--tmp-dir`.

Only autosomes (chr1-22) are used. The pipeline never assumes a fixed gene count;
all gene lists and sizes are derived at runtime.

### Cell-type handling

`celltype.type_map` maps raw labels to canonical types. Observation types
(default `Epithelial cells`) become tumor candidates; the remaining types are
mapped to diploid reference lineages through `celltype.ref_group_map`. The
reference set is screened for epithelial contamination using marker counts
(`decontam.markers`, default `EPCAM`, `CLDN18`).

---

## Running the batch / 批量运行

### Full run

```bash
python run_batch.py \
  --samples configs/samples.example.csv \
  --config configs/default_config.yaml \
  --stages 1,2,3,4 \
  --out-dir results \
  --tmp-dir ./tmp \
  --threads 8
```

### Useful options

```bash
# only some samples
python run_batch.py --samples samples.csv --config configs/default_config.yaml \
  --samples-subset sampleA,sampleC --tmp-dir ./tmp

# skip completed stages
python run_batch.py ... --stages 2,3,4 --resume

# inspect commands without executing
python run_batch.py ... --stages 1,2,3,4 --dry-run

# choose interpreters explicitly
python run_batch.py ... --python-bin python --rscript-bin Rscript
```

`--stages` accepts any subset (for example `1`, `1,3,4`, `2,3`). Stage 3 and
Stage 4 do not require re-running Stage 1/2 if their inputs already exist.

### Single stages

```bash
python scripts/01_prepare_inputs.py \
  --sample-id sampleA --h5ad data/sampleA.h5ad \
  --config configs/default_config.yaml \
  --out-dir results/sampleA/inputs --tmp-dir ./tmp \
  --platform xenium --spatial-unit metacell

TMPDIR=./tmp TEMP=./tmp TMP=./tmp \
Rscript --vanilla scripts/02_run_spatialinfercnv.R \
  --input-dir results/sampleA/inputs --out-dir results/sampleA/infercnv \
  --tmp-dir ./tmp --window-length 25 --cutoff 0.1 --sd-amplifier 1.5 \
  --threads 8 --target-chr chr9 --target-start 21000000 --target-end 22500000 \
  --core-genes MTAP,CDKN2A,CDKN2B

python scripts/03_call_9p21_mtap_clones.py \
  --sample-id sampleA --sample-dir results/sampleA \
  --config configs/default_config.yaml --tmp-dir ./tmp

python scripts/04_plot_cnv_summary.py \
  --sample-id sampleA --sample-dir results/sampleA --tmp-dir ./tmp
```

Cohort-level plotting (after several samples finish):

```bash
python scripts/04_plot_cnv_summary.py \
  --cohort-mode --cohort-dir results --tmp-dir ./tmp
```

### Smoke test

`tests/smoke_test.py` builds two tiny synthetic samples with a planted 9p21/MTAP
loss clone, an intact clone, and diploid references. It runs Stage 1, simulates
Stage 2 outputs, then exercises Stage 3, Stage 4, `--resume`, `--dry-run`, cohort
aggregation, and an R parse check. All scratch output goes to
`tmp/smoke_batch_test/`.

```bash
python tests/smoke_test.py            # uses the current interpreter
python tests/smoke_test.py --python-bin python --rscript-bin Rscript
```

---

## Outputs / 输出

```
results/
├── batch_run_summary.csv                    # per-sample/stage status + timing
├── cohort_all_clones_9p21_loss_calls.csv    # concatenated clone calls
├── cohort_roi_level_9p21_summary.csv        # concatenated ROI summaries
├── figures/                                 # cohort-level plots (optional)
└── <sample_id>/
    ├── inputs/                              # Stage 1
    │   ├── counts.mtx / genes.tsv / barcodes.tsv
    │   ├── annotations.txt / ref_groups.txt
    │   ├── gene_order_autosomes.tsv
    │   ├── metacell_metadata.csv
    │   ├── cell_to_metacell.csv.gz
    │   └── roi_summary_qc.csv
    ├── infercnv/                            # Stage 2
    │   ├── extracted/
    │   │   ├── arm_cnv_pre_denoise.csv.gz
    │   │   ├── arm_cnv_denoised.csv.gz
    │   │   ├── chr9_genes_pre_denoise.csv.gz (target-chr alias)
    │   │   ├── metacell_cnv_summary.csv
    │   │   ├── roi_level_summary.csv
    │   │   ├── SpatialInferCNV_subtrees.csv
    │   │   ├── retained_targetchr_genes.csv
    │   │   ├── sessionInfo.txt
    │   │   └── SUCCESS
    │   └── infercnv.observations.txt / infercnv.references.txt (if emitted)
    ├── clonal_analysis/                     # Stage 3
    │   ├── all_clones_9p21_loss_calls.csv
    │   ├── all_metacells_clone_assignments.csv
    │   ├── roi_level_9p21_summary.csv
    │   ├── core_level_9p21_summary.csv
    │   └── infercnv_subcluster_9p21_summary.csv
    ├── validation/                          # Stage 3
    │   ├── sensitivity_grid_results.csv
    │   ├── sensitivity_clone_stability.csv
    │   ├── regression_and_delta9p_validation.csv
    │   ├── cis_chr9_gene_validation.csv
    │   ├── single_cell_clone_assignments.csv.gz
    │   ├── trans_tme_clone_rings.csv
    │   ├── trans_tme_group_tests.csv
    │   ├── intrinsic_clone_scores.csv
    │   ├── intrinsic_pathway_tests.csv
    │   └── within_roi_heterogeneous_tests.csv
    └── figures/                             # Stage 4
        └── *.png
```

### Key tables

- **`all_clones_9p21_loss_calls.csv`** — one row per clone: ROI, clone id, the
  six-layer `layer`, DNA evidence (`dna_9p21_loss`, CNV median, z, HMM loss
  fraction, 9p-9q delta), RNA evidence (CP10k, ratios, OLS residual z), subtype
  fractions, size, and subcluster/subtree support.
- **`all_metacells_clone_assignments.csv`** — metacell-level clone and layer
  labels with coordinates and QC fields.
- **`roi_level_9p21_summary.csv`** — per-ROI dominant layer, presence of loss /
  intact layers, and clone counts.
- **`validation/sensitivity_grid_results.csv`** —
  **`validation/sensitivity_clone_stability.csv`** — per-threshold call counts
  and per-clone call stability over the CNV / MTAP / HMM grid.
- **`validation/regression_and_delta9p_validation.csv`** — Mann-Whitney /
  Spearman separation of DNA and RNA metrics versus intact clones.
- **`validation/cis_chr9_gene_validation.csv`** — cis chr9 gene-level
  separation with BH-FDR.
- **`validation/trans_tme_clone_rings.csv` / `validation/trans_tme_group_tests.csv`**
  — ring-resolved neighborhood composition and tests (Xenium single cells only).
- **`validation/single_cell_clone_assignments.csv.gz`** — single-cell clone /
  layer / ring assignments.
- **`validation/intrinsic_clone_scores.csv` / `validation/intrinsic_pathway_tests.csv`**
  — clone-level tumour-intrinsic pathway scores and tests (requires `--h5ad`).
- **`validation/within_roi_heterogeneous_tests.csv`** — within-ROI loss vs
  intact clone and metacell heterogeneity tests.

---

## Methodology / 方法学

### Stage 1 — spatial units and references

- **Metacell mode**: epithelial cells (observation types and, if provided,
  invasive subtypes) are clustered with KMeans on `(x, y)` within each ROI,
  targeting `metacell.epi_target` cells per metacell. Reference lineages are
  aggregated separately toward `metacell.ref_target`, capped at
  `ref_max_per_type` and downsampled to `ref_downsample_to`.
- **Spot mode**: every spot is a spatial unit; references are selected by spot
  class or cell type.
- References are decontaminated by removing units with epithelial marker counts
  above `decontam.max_counts` for any `decontam.markers`.

### Stage 2 — SpatialInferCNV / inferCNV

`infercnv::run` is called with `cutoff`, `denoise`, `sd_amplifier`, HMM `i6`,
Leiden tumor subclusters, and a platform-specific `window_length`
(`window_length_xenium`, `window_length_visium`, or an explicit override). The
script extracts 39 autosomal arms (chr1-22 p/q, excluding acrocentric p arms),
the target-chromosome gene matrix, per-metacell summaries, ROI summaries, and
SpatialInferCNV subtrees. All matrices are strictly read-only after extraction.

### Stage 3 — clone calling with dual evidence

1. **Clustering**: within each ROI, tumor metacells are standardized across the
   39 arms and clustered with Ward.D2. `K` is chosen from `clustering.K_candidates`
   by `0.6 * silhouette + 0.4 * spatial-6NN purity`; if the best silhouette is
   below `silhouette_min`, the ROI is treated as one clone.
2. **RNA ratios**: clone pseudobulk CP10k is compared with same-ROI diploid
   references, slide-level references, and the epithelial median. Depth / purity
   / differentiation effects are regressed out (OLS residual z), degrading
   gracefully when covariates are missing.
3. **Six layers** (dual evidence):
   - **Strict_9p21_MTAP_CoDel** — DNA 9p21 loss + MTAP low + CDKN2A/B low.
   - **Strict_9p21_CDKN2A_Loss_MTAP_Retained** — DNA loss + CDKN2A absolute/HMM
     evidence with differentiation context, MTAP not low.
   - **Chr9p_Hemizygous_Loss** — DNA loss without the RNA co-deletion pattern.
   - **Focal_MTAP_Silent_NoCNV** — MTAP low RNA without DNA loss.
   - **Diploid_Normal_Epi** — no DNA loss, differentiated, no HMM loss signal.
   - **9p21_Intact_Malignant** — remaining tumor clones.
4. **Three validation pillars**:
   - **Sensitivity** — re-calls over a grid of CNV / MTAP / HMM thresholds.
   - **Statistical separation** — Mann-Whitney / Spearman tests versus intact
     clones for DNA and RNA metrics.
   - **Spatial / cis specificity** — BH-FDR cis chr9p versus chr9q gene sets;
     optional single-cell TME rings (`tme.ring_radii`) and within-ROI
     heterogeneity; optional intrinsic-pathway scores from the input `h5ad`.

### Stage 4 — figures

Per sample: a dual-evidence scatter (DNA CNV versus MTAP ratio or residual z,
colored by layer) and, when `infercnv.observations.txt`/`references.txt` exist, a
genome-wide denoised siCNV heatmap with adaptive stratified sampling and target
region markers. Cohort mode aggregates layer composition and CNV trends.

---

## Configuration / 配置

`configs/default_config.yaml` is fully documented inline. The most frequently
adjusted blocks are:

| block | purpose |
|---|---|
| `seed`, `metadata_genes` | reproducibility and QC genes |
| `obs` | column mapping for cell type, ROI, coordinates, totals |
| `spatial` | `coords_key`, default `spatial_unit` |
| `celltype` | label mapping, observation types, reference lineages |
| `decontam` | epithelial marker screen for references |
| `metacell` | target sizes, minimum cells/counts, reference caps |
| `infercnv` | cutoff, window length, sd amplifier, HMM, threads, resume |
| `target` | target chromosome/region and core + landmark genes |
| `classification` | dual-evidence thresholds and layer order |
| `clustering` | K candidates, silhouette floor, spatial kNN, score weights |
| `sensitivity` | CNV / MTAP / HMM grids |
| `tme` | ring radii and minimum cells per group |
| `plot` | heatmap limits, sampling cap, DPI, scatter metric |

Thresholds in `classification` are exposed rather than hardcoded, so a new
cohort can recalibrate without editing code.

---

## Reproducibility notes / 可复现性说明

- Fixed `seed` drives sampling and clustering; KMeans and Ward are deterministic
  for a given input and seed.
- Stage 2 records `sessionInfo.txt`; Stage 1 writes a QC table per ROI.
- `run_batch.py` records per-sample status and wall time in
  `batch_run_summary.csv`.
- The pipeline never modifies input `h5ad` files and never writes outside
  `--out-dir` and `--tmp-dir`.
- No absolute user paths or panel-specific constants are embedded in the code;
  gene counts, ROI ids, and clone ids are derived at runtime.

---

## Citations / 引用

If you use this pipeline, please cite the underlying methods and tools:

- inferCNV / CopyKAT-style single-cell CNV inference:
  Patel AP et al. *Science* 2014; Tirosh I et al. *Nature* 2016.
- SpatialInferCNV and inferCNV software (vendor distributions).
- anndata: Virshup I et al. *Bioinformatics* 2021.
- scikit-learn: Pedregosa F et al. *JMLR* 2011.
- matplotlib: Hunter JD. *Computing in Science & Engineering* 2007.
- statsmodels: Seabold S, Perktold J. *SciPy* 2010.

Please also cite the original study that generated your spatial data.

---

## Disclaimer / 免责声明

This software is for **research use only**. It is not a medical device and must
not be used for clinical diagnosis, treatment decisions, or patient management.
CNV and 9p21/MTAP calls from spatial transcriptomics are computational
inferences; validate findings with orthogonal assays before biological or
clinical interpretation. The authors provide no warranty and accept no liability
for use of the software or its outputs.

本软件仅供科研使用，不构成医疗器械或临床诊断依据。空间转录组推断的 CNV 与
9p21/MTAP 判读均为计算推断，需经正交实验验证后方可用于生物学或临床解释。

---

## License

MIT License. See [LICENSE](LICENSE).
