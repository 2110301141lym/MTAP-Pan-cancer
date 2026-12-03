# MTAP-Pan-Cancer: Spatial 9p21/MTAP Copy-Number Inference and Clonal Classification Pipeline

[![Python 3.12](https://img.shields.io/badge/Python-3.12-2B5B84?style=flat-square)](https://www.python.org/)
[![R >= 4.4](https://img.shields.io/badge/R-%E2%89%A54.4-276DC3?style=flat-square)](https://www.r-project.org/)
[![Platforms](https://img.shields.io/badge/Platforms-Xenium%20%7C%20Visium-334155?style=flat-square)](#overview)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

A reproducible, configuration-driven batch pipeline for spatially resolved somatic copy-number variation (CNV) inference and dual-evidence clonal classification of **chr9p21** (*MTAP*, *CDKN2A*, and *CDKN2B*) deletions across single-cell (10x Genomics Xenium) and spot-based (10x Genomics Visium) spatial transcriptomics cohorts.

---

## Contents

- [Overview](#overview)
- [Analytical Workflow](#analytical-workflow)
- [Installation](#installation)
- [Input Specification](#input-specification)
- [Usage](#usage)
- [Dual-Evidence Clonal Classification](#dual-evidence-clonal-classification)
- [Output Structure](#output-structure)
- [Configuration](#configuration)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [License](#license)

---

## Overview

Accurate identification of focal **chr9p21** (*MTAP*/*CDKN2A*/*CDKN2B*) copy-number loss in spatial transcriptomics is confounded by two orthogonal limitations: CNV smoothing and denoising can attenuate focal deletions, whereas gene-expression reduction alone cannot reliably distinguish homozygous co-deletion from hemizygous loss, sequencing-depth dropout, or normal epithelial differentiation.

This pipeline addresses both limitations through a four-stage batch framework combining **SpatialInferCNV / inferCNV** with **depth- and differentiation-adjusted cis-expression analysis**:

| Component | Implementation |
| :--- | :--- |
| **Multi-platform spatial units** | Supports lineage- and ROI-restricted spatial metacell aggregation for single-cell platforms (Xenium; `window_length = 25`) and direct spot-level analysis for Visium (`window_length = 101`). |
| **Purified diploid references** | Screens non-epithelial reference lineages for epithelial contamination (`EPCAM`, `CLDN18`) and applies ROI-stratified, depth-prioritized downsampling. |
| **Dual-evidence clonal calling** | Integrates pre-denoise chr9p21 CNV, reference-standardized z-scores, HMM-i6 loss fractions, intra-arm `chr9p21 − chr9q` differences, pseudobulk CP10k ratios, and OLS expression residual z-scores across six mutually exclusive layers. |
| **Three-pillar validation** | Automatically executes a 45-combination threshold sensitivity grid, threshold-free continuous separation tests (Mann-Whitney U, Cliff's δ, Spearman), cis chr9p vs. chr9q BH-FDR tests, and single-cell concentric microenvironment ring profiling. |
| **Cohort batch orchestration** | `run_batch.py` manages per-sample execution, checkpoint resumption (`--resume`), dry-run inspection (`--dry-run`), isolated scratch storage, and cohort-level table and figure aggregation. |

---

## Analytical Workflow

```mermaid
flowchart TD
    IN["Sample Manifest (samples.csv) + Configuration (config.yaml)<br/>AnnData (.h5ad) with optional cell-type and ROI polygon tables"] --> S1

    subgraph S1["Stage 1: Input Preparation and Reference Purification (Python)"]
        A1["GRCh38 Autosomal Gene Alignment (chr1–chr22)"] --> A2["ROI Assignment (FOV Polygons, obs Column, or Whole Slide)"]
        A2 --> A3["Spatial Metacells (K-means) or Direct Spot Mode<br/>Reference Decontamination and Stratified Downsampling"]
    end

    S1 --> S2

    subgraph S2["Stage 2: Copy-Number Inference and Extraction (R)"]
        B1["SpatialInferCNV / inferCNV<br/>Leiden Subclusters, Denoising, and HMM-i6"] --> B2["Pre-Denoise, Denoised, and HMM-i6 Matrices<br/>39 Autosomal Arms, chr9p21 Locus, and Subtrees"]
    end

    S2 --> S3

    subgraph S3["Stage 3: Clonal Decomposition, Classification, and Validation (Python)"]
        C1["Intra-ROI Ward.D2 Clustering (39 Arms)<br/>Optimal K = 0.6 × Silhouette + 0.4 × Spatial 6-NN Purity"] --> C2["Pseudobulk CP10k Ratios and OLS Residual z-Scores<br/>Six-Layer Dual-Evidence Classification"]
        C2 --> C3["Three-Pillar Validation<br/>45-Grid Sensitivity, Continuous Tests, Cis 9p vs. 9q, and TME Rings"]
    end

    S3 --> S4

    subgraph S4["Stage 4: Visualization and Cohort Aggregation (Python)"]
        D1["Dual-Evidence Quadrant Scatter"]
        D2["Genome-Wide Denoised CNV Heatmap"]
        D3["Merged Cohort Tables and Summary Figures"]
    end

    style IN fill:#F8FAFC,stroke:#475569,color:#0F172A
    style S1 fill:#F8FAFC,stroke:#334155,color:#0F172A
    style S2 fill:#F1F5F9,stroke:#1E3A8A,color:#0F172A
    style S3 fill:#FEF2F2,stroke:#991B1B,color:#0F172A
    style S4 fill:#F8FAFC,stroke:#334155,color:#0F172A
```

---

## Installation

### 1. Conda Environment

```bash
conda env create -f environment.yml
conda activate spatialinfercnv-9p21
```

### 2. R Dependencies (`infercnv` and `SpatialInferCNV`)

Core R utilities (`Matrix`, `data.table`, `ape`, `phylogram`) are specified in [`environment.yml`](environment.yml). Install `infercnv` and `SpatialInferCNV` into the same R (≥ 4.4) environment:

```r
install.packages("BiocManager")
BiocManager::install("infercnv")

# Install SpatialInferCNV from its source distribution, then verify:
library(SpatialInferCNV)
library(infercnv)
```

> [!IMPORTANT]
> **Scratch Directory Isolation**: All stages require a project-local `--tmp-dir` (for example, `./tmp`). To protect shared system partitions, the pipeline explicitly rejects `/tmp` and `/tmp/*` and routes `TMPDIR`, `TEMP`, `TMP`, and `MPLCONFIGDIR` into `--tmp-dir`.

---

## Input Specification

### Sample Manifest (`samples.csv`)

A single manifest supports mixed Xenium and Visium cohorts (template: [`configs/samples.example.csv`](configs/samples.example.csv)):

| Column | Required | Description |
| :--- | :---: | :--- |
| `sample_id` | Yes | Unique sample identifier used as the output subdirectory name |
| `h5ad_path` | Yes | Path to raw counts AnnData (`.h5ad`) containing spatial coordinates |
| `celltype_csv` | No | External cell-type table (e.g., RCTD); if empty, cell types are read from `adata.obs` |
| `fov_polygon_csv` | No | ROI/TMA polygon vertices CSV; if empty, uses `obs.roi_col` or treats the slide as a single ROI |
| `platform` | Yes | `xenium` (default `window_length = 25`) or `visium` (default `window_length = 101`) |
| `spatial_unit` | Yes | `metacell` (spatial K-means aggregation) or `spot` (direct spot-level inference) |
| `counts_layer` | No | AnnData layer storing raw integer counts; empty defaults to `adata.X` |

```csv
sample_id,h5ad_path,celltype_csv,fov_polygon_csv,platform,spatial_unit,counts_layer
sampleA,data/sampleA.h5ad,data/sampleA_celltypes.csv,data/sampleA_fov.csv,xenium,metacell,
sampleB,data/sampleB.h5ad,,,visium,spot,
```

### Gene Coordinate Reference

Specify **one** coordinate source in [`configs/default_config.yaml`](configs/default_config.yaml):
- `gene_order_path`: Four-column headerless TSV (`gene  chr  start  end`).
- `gtf_path`: GENCODE or Ensembl GTF file (parsed once and cached under `--tmp-dir`).

Only GRCh38 autosomes (`chr1`–`chr22`) are retained; sex chromosomes (`chrX`, `chrY`) and mitochondrial genes (`chrM`) are excluded automatically.

---

## Usage

### Batch Execution

```bash
python run_batch.py \
  --samples configs/samples.example.csv \
  --config configs/default_config.yaml \
  --stages 1,2,3,4 \
  --out-dir results \
  --tmp-dir ./tmp \
  --threads 8
```

### Common Workflow Options

```bash
# Inspect commands without executing
python run_batch.py --samples samples.csv --config configs/default_config.yaml \
  --stages 1,2,3,4 --out-dir results --tmp-dir ./tmp --dry-run

# Resume from completed stage sentinels
python run_batch.py --samples samples.csv --config configs/default_config.yaml \
  --stages 1,2,3,4 --out-dir results --tmp-dir ./tmp --resume

# Run downstream calling and plotting on selected samples
python run_batch.py --samples samples.csv --config configs/default_config.yaml \
  --samples-subset sampleA,sampleB --stages 3,4 --out-dir results --tmp-dir ./tmp
```

### Installation Verification (Synthetic Smoke Test)

```bash
python tests/smoke_test.py
```

The smoke test synthesizes a two-sample cohort containing planted 9p21/*MTAP* co-deleted and intact clones, verifies Stages 1, 3, and 4 (scatter plots, genome-wide heatmaps, cohort aggregation, `--resume`, and `--dry-run`), and validates R syntax parsing for Stage 2.

<details>
<summary>Standalone Stage Commands</summary>

```bash
# Stage 1: Input preparation and spatial metacell/spot construction
python scripts/01_prepare_inputs.py \
  --sample-id sampleA --h5ad data/sampleA.h5ad \
  --config configs/default_config.yaml \
  --out-dir results/sampleA/inputs --tmp-dir ./tmp \
  --platform xenium --spatial-unit metacell

# Stage 2: SpatialInferCNV inference (export TMPDIR prior to launching Rscript)
TMPDIR=./tmp TEMP=./tmp TMP=./tmp Rscript --vanilla scripts/02_run_spatialinfercnv.R \
  --input-dir results/sampleA/inputs --out-dir results/sampleA/infercnv \
  --tmp-dir ./tmp --window-length 25 --cutoff 0.1 --sd-amplifier 1.5 \
  --threads 8 --target-chr chr9 --target-start 21000000 --target-end 22500000 \
  --core-genes MTAP,CDKN2A,CDKN2B

# Stage 3: Clonal decomposition, six-layer classification, and three-pillar validation
python scripts/03_call_9p21_mtap_clones.py \
  --sample-id sampleA --sample-dir results/sampleA \
  --config configs/default_config.yaml --tmp-dir ./tmp --h5ad data/sampleA.h5ad

# Stage 4: Sample-level and cohort-level figures
python scripts/04_plot_cnv_summary.py \
  --sample-id sampleA --sample-dir results/sampleA --tmp-dir ./tmp

python scripts/04_plot_cnv_summary.py \
  --cohort-mode --cohort-dir results --tmp-dir ./tmp
```

</details>

---

## Dual-Evidence Clonal Classification

Within each ROI containing at least 25 epithelial units, standardized 39-arm pre-denoise CNV profiles are partitioned via Ward.D2 hierarchical clustering across $K \in \{2, 3, 4\}$ (minimum 10 units per clone), selecting $K$ to maximize $0.6 \times \text{Silhouette} + 0.4 \times \text{Spatial 6-NN Purity}$ (retaining $K = 1$ when maximum silhouette $< 0.15$). Clone-level expression is quantified as pseudobulk CP10k and adjusted for sequencing depth, epithelial purity (`EPCAM`), and differentiation via OLS regression.

> [!NOTE]
> **DNA 9p21 Loss Gate**: Clone median pre-denoise chr9p21 CNV ≤ `0.93`, reference-standardized $z \le -1.5$, and either HMM-i6 loss across ≥ `30%` of chr9p21 genes or `chr9p21 − chr9q ≤ −0.05`.
>
> **Cis-RNA Depletion Criteria**: `MTAP_low` requires clone pseudobulk CP10k ratios ≤ `0.35` relative to both matched diploid references and the epithelial baseline; `CDK_low` requires *CDKN2A* or *CDKN2B* ratio ≤ `0.35` relative to the epithelial baseline.

| Stratum | Class Label | DNA 9p21 Gate | Cis-RNA and Context Criteria | Biological Interpretation |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `Strict_9p21_MTAP_CoDel` | Pass | `MTAP_low` and `CDK_low` | High-confidence homozygous 9p21/*MTAP* co-deletion |
| 2 | `Strict_9p21_CDKN2A_Loss_MTAP_Retained` | Pass | Excluding Stratum 1; *CDKN2A* ≤ `0.15` CP10k, HMM loss ≥ `0.50`, diff. epi `< 0.30` | Focal *CDKN2A* deletion sparing *MTAP* |
| 3 | `Chr9p_Hemizygous_Loss` | Pass | All remaining DNA-loss clones | Hemizygous 9p loss or partial dosage reduction |
| 4 | `Focal_MTAP_Silent_NoCNV` | Fail | `MTAP_low` and diff. epi `< 0.50` | Candidate micro-deletion or epigenetic *MTAP* silencing |
| 5 | `Diploid_Normal_Epi` | Fail | Excluding Stratum 4; diff. epi ≥ `0.45` and HMM loss `< 0.10` | Diploid differentiated normal epithelium |
| 6 | `9p21_Intact_Malignant` | Fail | All remaining clones | Malignant clones retaining intact 9p21/*MTAP* |

### Validation Framework

1. **Threshold sensitivity (Pillar 1)**: Re-evaluates calls across a 45-combination grid (`CNV ∈ {0.88, 0.90, 0.92, 0.93, 0.95}`, `MTAP ratio ∈ {0.25, 0.35, 0.45}`, `HMM loss ∈ {0.20, 0.30, 0.50}`) to quantify per-clone stability.
2. **Threshold-free separation (Pillar 2)**: Evaluates OLS cis-expression residual z-scores and `chr9p21 − chr9q` differences against intact malignant clones using two-sided Mann-Whitney U tests, Cliff's δ, and Spearman correlations.
3. **Cis/trans specificity (Pillar 3)**: Tests all retained chr9p versus chr9q genes with Benjamini-Hochberg FDR adjustment (`FDR < 0.05`), projects clone labels onto single-cell coordinates for concentric microenvironment ring analysis (`0–30`, `30–80`, and `80–150 μm`), scores tumor-intrinsic pathways, and performs paired Wilcoxon tests within heterogeneous ROIs.

---

## Output Structure

```text
results/
├── batch_run_summary.csv                       # Per-sample and per-stage execution status and runtime
├── cohort_all_clones_9p21_loss_calls.csv       # Concatenated clone calls across all samples
├── cohort_roi_level_9p21_summary.csv           # Concatenated ROI summaries across all samples
├── figures/cohort_9p21_layer_summary.png       # Cohort layer composition and chr9p21 CNV overview
└── <sample_id>/
    ├── inputs/                                 # Stage 1: counts.mtx, gene order, metacell metadata, ROI QC
    ├── infercnv/extracted/                     # Stage 2: pre/denoise/HMM matrices, 39-arm CNV, subtrees, SUCCESS
    ├── clonal_analysis/                        # Stage 3: clone calls, metacell labels, ROI and subcluster summaries
    ├── validation/                             # Stage 3: sensitivity grid, OLS/cis tests, TME rings, pathway scores
    └── figures/                                # Stage 4: dual_evidence_clone_scatter.png, genomewide_sicnv_heatmap.png
```

<details>
<summary>Detailed Output File Manifest</summary>

- **Stage 1 (`inputs/`)**: `counts.mtx`, `genes.tsv`, `barcodes.tsv`, `annotations.txt`, `ref_groups.txt`, `gene_order_autosomes.tsv`, `metacell_metadata.csv`, `cell_to_metacell.csv.gz`, `roi_summary_qc.csv`.
- **Stage 2 (`infercnv/extracted/`)**: `arm_cnv_pre_denoise.csv.gz`, `arm_cnv_denoised.csv.gz`, `chr9_genes_pre_denoise.csv.gz`, `chr9_genes_denoised.csv.gz`, `chr9_genes_hmm_i6.csv.gz` (plus generic `targetchr_genes_*.csv.gz`), `metacell_cnv_summary.csv`, `roi_level_summary.csv`, `retained_targetchr_genes.csv`, `SpatialInferCNV_subtrees.csv`, `sessionInfo.txt`, `SUCCESS`.
- **Stage 3 (`clonal_analysis/` and `validation/`)**: `all_clones_9p21_loss_calls.csv`, `all_metacells_clone_assignments.csv`, `roi_level_9p21_summary.csv`, `core_level_9p21_summary.csv`, `infercnv_subcluster_9p21_summary.csv`, `sensitivity_grid_results.csv`, `sensitivity_clone_stability.csv`, `regression_and_delta9p_validation.csv`, `cis_chr9_gene_validation.csv`, `single_cell_clone_assignments.csv.gz`, `trans_tme_clone_rings.csv`, `trans_tme_group_tests.csv`, `intrinsic_clone_scores.csv`, `intrinsic_pathway_tests.csv`, `within_roi_heterogeneous_tests.csv`.
- **Stage 4 (`figures/`)**: `dual_evidence_clone_scatter.png`, `genomewide_sicnv_heatmap.png`.

</details>

---

## Configuration

All biological thresholds, cell-type mappings, contamination filters, and plotting parameters are centralized in [`configs/default_config.yaml`](configs/default_config.yaml) so new cohorts can be processed without modifying source code.

<details>
<summary>Configuration Block Summary</summary>

| Section | Key Parameters | Role |
| :--- | :--- | :--- |
| `gene_order_path` / `gtf_path` | `gtf_cache_name` | GRCh38 autosomal gene coordinate reference |
| `obs` / `spatial` | `celltype_col`, `subtype_col`, `roi_col`, `coords_key`, `spatial_unit` | AnnData column mapping and spatial unit mode |
| `celltype` | `type_map`, `observation_types`, `ref_group_map`, `ref_order` | Observation and diploid reference lineage mapping |
| `decontam` | `markers` (`EPCAM`, `CLDN18`), `max_counts` (`1`) | Epithelial contamination screen for reference cells |
| `metacell` | `epi_target` (`35`), `ref_target` (`45`), `min_mc_cells` (`10`), `min_mc_counts` (`2000`) | Spatial aggregation QC and stratified downsampling |
| `infercnv` | `cutoff` (`0.1`), `window_length_xenium` (`25`), `window_length_visium` (`101`), `sd_amplifier` (`1.5`), `hmm_type` (`i6`) | SpatialInferCNV and inferCNV inference parameters |
| `target` | `chr` (`chr9`), `start` (`21000000`), `end` (`22500000`), `core_genes` | Target locus coordinates and landmark genes |
| `classification` | `cnv_thr` (`0.93`), `z_ref_thr` (`-1.5`), `hmm_thr` (`0.30`), `mtap_ratio_thr` (`0.35`) | Dual-evidence six-layer thresholds |
| `clustering` | `K_candidates` (`[2, 3, 4]`), `silhouette_min` (`0.15`), `spatial_knn` (`6`) | Intra-ROI Ward.D2 and spatial purity parameters |
| `sensitivity` / `tme` | `cnv_grid`, `mtap_grid`, `hmm_grid`, `ring_radii` (`[30, 80, 150]`) | Validation grid and concentric TME distance bands |
| `plot` | `vmin` (`0.85`), `vmax` (`1.15`), `max_plot_cells_heatmap` (`2000`), `dpi` (`300`) | Figure display limits and resolution |

</details>

---

## Reproducibility

- Fixed random seeds control K-means aggregation, stratified sampling, and clustering; Ward.D2 clustering is deterministic for identical inputs.
- Stage 2 exports R package provenance (`sessionInfo.txt`), and `run_batch.py` logs per-sample commands, exit codes, and runtimes to `batch_run_summary.csv`.
- Input `.h5ad` files are opened strictly read-only; no dataset-specific gene counts, sample identifiers, or local user paths are hardcoded.

---

## Citation

If you use this workflow, please cite the underlying statistical methods and software packages:

- Patel AP *et al.* Single-cell RNA-seq highlights intratumoral heterogeneity in primary glioblastoma. *Science* **344**, 1396–1401 (2014).
- Tirosh I *et al.* Dissecting the multicellular ecosystem of metastatic melanoma by single-cell RNA-seq. *Science* **352**, 189–196 (2016).
- Erickson A *et al.* Spatially resolved clonal copy number alterations in benign and malignant tissue. *Nature* **608**, 360–367 (2022).
- Virshup I *et al.* anndata: Annotated data. *Bioinformatics* (2021).
- Pedregosa F *et al.* Scikit-learn: Machine learning in Python. *J. Mach. Learn. Res.* **12**, 2825–2830 (2011).

---

> [!CAUTION]
> **Research Use Only**: This software is provided strictly for academic research. Spatial copy-number and 9p21/*MTAP* calls represent computational inferences and should be confirmed by orthogonal molecular assays (e.g., DNA sequencing, FISH, or immunohistochemistry) prior to biological or clinical interpretation.

## License

This project is released under the [MIT License](LICENSE).
