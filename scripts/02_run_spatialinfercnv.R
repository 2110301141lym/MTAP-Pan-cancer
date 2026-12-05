#!/usr/bin/env Rscript
# =============================================================================
# Stage 2 -- SpatialInferCNV / inferCNV run + structured extraction
#
# Pure base-R CLI (no optparse/argparse dependency). Reads Stage-1 inputs and
# writes the inferCNV object tree plus an `extracted/` folder of tidy matrices
# consumed by Stage 3.
#
# Example:
#   Rscript --vanilla scripts/02_run_spatialinfercnv.R \
#     --input-dir results/sampleA/inputs --out-dir results/sampleA/infercnv \
#     --tmp-dir tmp --window-length 25 --threads 8 \
#     --target-chr chr9 --target-start 21000000 --target-end 22500000 \
#     --core-genes MTAP,CDKN2A,CDKN2B --seed 20260101 --resume true
# =============================================================================

suppressWarnings(suppressMessages({
  library(SpatialInferCNV)
  library(infercnv)
  library(Matrix)
  library(data.table)
  library(phylogram)
  library(ape)
}))

# ------------------------------------------------------------------ base-R CLI
parse_args <- function(argv) {
  out <- list()
  i <- 1L
  while (i <= length(argv)) {
    a <- argv[i]
    if (startsWith(a, "--")) {
      key <- sub("^--", "", a)
      if (grepl("=", key, fixed = TRUE)) {
        kv <- strsplit(key, "=", fixed = TRUE)[[1]]
        out[[kv[1]]] <- paste(kv[-1], collapse = "=")
        i <- i + 1L
      } else if (i == length(argv) || startsWith(argv[i + 1L], "--")) {
        out[[key]] <- TRUE                       # boolean flag
        i <- i + 1L
      } else {
        out[[key]] <- argv[i + 1L]
        i <- i + 2L
      }
    } else {
      i <- i + 1L
    }
  }
  out
}
A <- parse_args(commandArgs(trailingOnly = TRUE))
cv <- function(name, default = NULL) if (!is.null(A[[name]])) A[[name]] else default
as_flag <- function(x, default = FALSE) {
  if (is.null(x)) return(default)
  if (is.logical(x)) return(x)
  tolower(as.character(x)) %in% c("1", "true", "t", "yes", "y", "on")
}

input_dir     <- cv("input-dir")
out_dir       <- cv("out-dir")
tmp_dir       <- cv("tmp-dir")
window_length <- as.integer(cv("window-length", 25))
cutoff        <- as.numeric(cv("cutoff", 0.1))
sd_amplifier  <- as.numeric(cv("sd-amplifier", 1.5))
threads       <- as.integer(cv("threads", 8))
target_chr    <- cv("target-chr", "chr9")
target_start  <- as.numeric(cv("target-start", 21000000))
target_end    <- as.numeric(cv("target-end", 22500000))
core_genes    <- trimws(strsplit(cv("core-genes", "MTAP,CDKN2A,CDKN2B"), ",")[[1]])
seed          <- as.integer(cv("seed", 20260101))
resume        <- as_flag(cv("resume", "true"), TRUE)
analysis_mode <- cv("analysis-mode", "subclusters")
partition_method <- cv("partition-method", "leiden")
leiden_resolution <- cv("leiden-resolution", "auto")
if (leiden_resolution != "auto") leiden_resolution <- as.numeric(leiden_resolution)
hmm_type <- cv("hmm-type", "i6")
bayes_max_p_normal <- as.numeric(cv("bayes-max-p-normal", 0))
if (hmm_type != "i6") stop("Stage-3 loss fractions require HMM i6 states")

if (is.null(input_dir) || is.null(out_dir) || is.null(tmp_dir)) {
  stop("Required: --input-dir --out-dir --tmp-dir")
}
tmp_dir <- normalizePath(tmp_dir, mustWork = FALSE)
if (tmp_dir %in% c("/tmp") || startsWith(tmp_dir, "/tmp/")) {
  stop("Refusing system scratch dir '/tmp'; use a project-local --tmp-dir.")
}
dir.create(tmp_dir, showWarnings = FALSE, recursive = TRUE, mode = "0777")
Sys.setenv(TMPDIR = tmp_dir, TEMP = tmp_dir, TMP = tmp_dir)
dir.create(file.path(tmp_dir, "Rtmp"), showWarnings = FALSE, recursive = TRUE)
if (!startsWith(normalizePath(tempdir(), mustWork = TRUE), tmp_dir)) {
  stop("tempdir() is not under --tmp-dir: ", tempdir(), "\n",
       "If you launch this Rscript directly (outside run_batch.py) you must export the ",
       "scratch variables before R starts, e.g.:\n",
       "  TMPDIR=", tmp_dir, " TEMP=", tmp_dir, " TMP=", tmp_dir,
       " Rscript --vanilla scripts/02_run_spatialinfercnv.R ...\n",
       "run_batch.py injects TMPDIR/TEMP/TMP automatically; doing it from inside this ",
       "script is too late because R fixes tempdir() at startup.")
}

set.seed(seed)
options(scipen = 100, bitmapType = "cairo")

T0 <- Sys.time()
say <- function(...) {
  cat(sprintf("[%s] %s\n", format(Sys.time(), "%H:%M:%S"), sprintf(...)))
  flush.console()
}
say("=== Stage 2: SpatialInferCNV (%s) ===", basename(out_dir))
say("tempdir() = %s", tempdir())
say("window_length=%d cutoff=%g sd_amplifier=%g threads=%d",
    window_length, cutoff, sd_amplifier, threads)

EX <- file.path(out_dir, "extracted")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
dir.create(EX, showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------ load inputs
say("Loading Stage-1 inputs from %s", input_dir)
counts <- as(Matrix::readMM(file.path(input_dir, "counts.mtx")), "CsparseMatrix")
genes  <- readLines(file.path(input_dir, "genes.tsv"))
bcodes <- readLines(file.path(input_dir, "barcodes.tsv"))
if (nrow(counts) != length(genes) || ncol(counts) != length(bcodes)) {
  stop("counts dims do not match genes/barcodes")
}
rownames(counts) <- genes
colnames(counts) <- bcodes
say("counts: %d genes x %d units ; nnz = %d", nrow(counts), ncol(counts), length(counts@x))

ann <- fread(file.path(input_dir, "annotations.txt"), header = FALSE,
             col.names = c("metacell_id", "group_name"), sep = "\t")
ref_groups <- readLines(file.path(input_dir, "ref_groups.txt"))
ref_groups <- ref_groups[nzchar(ref_groups)]
gene_order_file <- file.path(input_dir, "gene_order_autosomes.tsv")
if (!file.exists(gene_order_file)) stop("Missing gene_order_autosomes.tsv")

# ------------------------------------------------------------------ infercnv run
say("Building infercnv object ...")
icn <- CreateInfercnvObject(
  raw_counts_matrix = counts,
  annotations_file  = file.path(input_dir, "annotations.txt"),
  delim             = "\t",
  gene_order_file   = gene_order_file,
  ref_group_names   = ref_groups,
  chr_exclude       = c("chrX", "chrY", "chrM")
)
say("object: expr %d x %d ; %d obs groups ; %d ref groups",
    nrow(icn@expr.data), ncol(icn@expr.data),
    length(icn@observation_grouped_cell_indices),
    length(icn@reference_grouped_cell_indices))

say("Launching infercnv::run (long step) ...")
icn_final <- infercnv::run(
  icn,
  cutoff            = cutoff,
  cluster_by_groups = TRUE,
  denoise           = TRUE,
  sd_amplifier      = sd_amplifier,
  analysis_mode     = analysis_mode,
  tumor_subcluster_partition_method = partition_method,
  leiden_resolution = leiden_resolution,
  HMM               = TRUE,
  HMM_type          = hmm_type,
  HMM_report_by     = "subcluster",
  BayesMaxPNormal   = bayes_max_p_normal,
  window_length     = window_length,
  num_threads       = threads,
  plot_steps        = FALSE,
  no_plot           = FALSE,
  output_format     = "png",
  write_expr_matrix = TRUE,
  write_phylo       = TRUE,
  resume_mode       = resume,
  out_dir           = out_dir
)
say("infercnv::run finished after %.1f min", as.numeric(difftime(Sys.time(), T0, units = "mins")))

# ------------------------------------------------------------------ extraction helpers
stepnum <- function(f) as.integer(sub("^([0-9]+)_.*$", "\\1", basename(f)))
ed <- function(o) { m <- as.matrix(o@expr.data); storage.mode(m) <- "double"; m }
cmean <- function(M) {
  if (is.null(dim(M))) return(as.numeric(M))
  if (nrow(M) == 0) return(rep(NA_real_, ncol(M)))
  cm <- colMeans(M, na.rm = TRUE); cm[is.nan(cm)] <- NA_real_; cm
}

pick_pre_obj <- function(out_dir) {
  f <- list.files(out_dir, pattern = "\\.infercnv_obj$", full.names = TRUE)
  if (!length(f)) return(NA_character_)
  b <- basename(f)
  cand <- grepl("tumor_subclusters|no_subclustering|invert_log_transform|recentered_cells_by_chr|smoothed_by_chr", b)
  excl <- grepl("HMM_pred|mask_nonDE|denoise|remove_outlier|Bayes|incoming|reduced_by_cutoff|normalized_by_depth|logtransformed|scaled|split_|remove_ref_avg|apply_max_centered|remove_gene|preliminary|run.final", b)
  f2 <- f[cand & !excl]
  if (!length(f2)) return(NA_character_)
  f2[order(stepnum(f2), decreasing = TRUE)][1]
}
pick_hmm_obj <- function(out_dir) {
  f <- list.files(out_dir, pattern = "^[0-9]+_HMM_pred.*infercnv_obj$", full.names = TRUE)
  f <- f[!grepl("Bayes|repr_intensities", basename(f))]
  if (!length(f)) return(NA_character_)
  f[order(stepnum(f), decreasing = TRUE)][1]
}

den_file <- file.path(out_dir, "run.final.infercnv_obj")
if (!file.exists(den_file)) stop("Missing run.final.infercnv_obj; inferCNV did not finish.")
den_o <- icn_final
M_den <- ed(den_o)

pre_file <- pick_pre_obj(out_dir)
if (!is.na(pre_file)) {
  pre_o <- readRDS(pre_file); M_pre <- ed(pre_o)
  say("pre-denoise object: %s", basename(pre_file))
} else {
  say("WARNING: no pre-denoise object found; using denoised matrix as pre.")
  pre_o <- den_o; M_pre <- M_den
}
hmm_file <- pick_hmm_obj(out_dir)
if (!is.na(hmm_file)) {
  hmm_o <- readRDS(hmm_file); M_hmm <- ed(hmm_o)
  say("HMM object: %s ; states: %s", basename(hmm_file),
      paste(sort(unique(as.vector(M_hmm))), collapse = ","))
} else {
  say("WARNING: no HMM object found; HMM evidence will be unavailable.")
  M_hmm <- matrix(NA_real_, nrow(M_den), ncol(M_den), dimnames = dimnames(M_den))
}

common_genes <- Reduce(intersect, list(rownames(M_pre), rownames(M_den), rownames(M_hmm)))
common_cols  <- Reduce(intersect, list(colnames(M_pre), colnames(M_den), colnames(M_hmm)))
M_pre <- M_pre[common_genes, common_cols, drop = FALSE]
M_den <- M_den[common_genes, common_cols, drop = FALSE]
M_hmm <- M_hmm[common_genes, common_cols, drop = FALSE]
say("common genes=%d ; common units=%d", length(common_genes), length(common_cols))

# ------------------------------------------------------------------ gene order / arms
go <- pre_o@gene_order[common_genes, , drop = FALSE]
if (!identical(rownames(go), common_genes)) go <- go[common_genes, , drop = FALSE]
centro <- data.frame(
  chr   = paste0("chr", 1:22),
  start = c(121700000,91800000,87200000,48200000,46100000,58500000,58100000,43200000,42200000,
            38000000,51000000,33200000,16500000,16100000,17500000,35300000,22700000,15400000,
            24200000,26300000,10900000,13700000),
  end   = c(125100000,96000000,91200000,51800000,51400000,62600000,63800000,47200000,47300000,
            41600000,55800000,37800000,18900000,18200000,20500000,38400000,27400000,21500000,
            28100000,29400000,13000000,17400000)
)
bnd <- setNames((centro$start + centro$end) / 2, centro$chr)
acro_p <- c("chr13p", "chr14p", "chr15p", "chr21p", "chr22p")
go$arm <- ifelse(go$start < bnd[go$chr], paste0(go$chr, "p"), paste0(go$chr, "q"))
go$arm[go$arm %in% acro_p] <- NA_character_
arms <- sort(unique(go$arm[!is.na(go$arm)]))
say("arms retained (excl acrocentric p): %d", length(arms))

p_lab <- paste0(target_chr, "p"); q_lab <- paste0(target_chr, "q")
m_p    <- go$chr == target_chr & go$arm == p_lab
m_q    <- go$chr == target_chr & go$arm == q_lab
m_region <- go$chr == target_chr & go$start >= target_start & go$start <= target_end
m_p_flank <- m_p & !m_region
m_core <- common_genes %in% core_genes
say("%s genes=%d ; %s genes=%d ; region genes=%d (%s) ; core genes present=%s",
    p_lab, sum(m_p), q_lab, sum(m_q), sum(m_region),
    paste(common_genes[m_region], collapse = ","),
    paste(common_genes[common_genes %in% core_genes], collapse = ","))

# ------------------------------------------------------------------ subclusters
sc_of_col <- setNames(rep(NA_character_, ncol(M_den)), colnames(M_den))
n_subclusters <- 0L
ts <- tryCatch(den_o@tumor_subclusters, error = function(e) NULL)
if (!is.null(ts) && !is.null(ts$subclusters)) {
  flat <- unlist(ts$subclusters, recursive = FALSE)
  for (k in seq_along(flat)) {
    idx <- flat[[k]]
    if (is.character(idx)) idx <- match(idx, colnames(M_den))
    sc_of_col[idx] <- names(flat)[k]
  }
  n_subclusters <- length(flat)
}
say("subclusters mapped: %d covering %d units", n_subclusters, sum(!is.na(sc_of_col)))

ann_map <- setNames(ann$group_name, ann$metacell_id)
grp_of_col <- unname(ann_map[colnames(M_den)])
is_ref <- grp_of_col %in% ref_groups

# ------------------------------------------------------------------ subtree structure
subtrees <- data.table(tree_id = character(), tree_index = integer(), Node = character(),
                       n_tips = integer(), Barcode = character())
dendro_files <- list.files(out_dir, pattern = "observations_dendrogram\\.txt$", full.names = TRUE)
trees <- NULL
if (length(dendro_files)) {
  pref <- dendro_files[grepl("HMM_pred", basename(dendro_files))]
  df <- if (length(pref)) pref[1] else dendro_files[1]
  trees <- tryCatch(ape::read.tree(df), error = function(e) NULL)
}
if (is.null(trees)) {
  hc <- tryCatch(den_o@tumor_subclusters$hc, error = function(e) NULL)
  tl <- list()
  obs_groups <- setdiff(unique(ann$group_name), ref_groups)
  if (!is.null(hc)) for (g in obs_groups) {
    if (!is.null(hc[[g]])) {
      h <- hc[[g]]
      if (is.null(h$labels)) h$labels <- colnames(M_den)[den_o@observation_grouped_cell_indices[[g]]]
      tl[[g]] <- ape::as.phylo(h)
    }
  }
  if (length(tl) == 1) trees <- tl[[1]] else if (length(tl) > 1) trees <- structure(tl, class = "multiPhylo")
}
if (!is.null(trees)) {
  tree_list <- if (inherits(trees, "multiPhylo")) trees else list(trees)
  rows <- list()
  for (ti in seq_along(tree_list)) {
    tr <- tree_list[[ti]]
    if (is.null(tr$tip.label) || length(tr$tip.label) < 2 || is.null(tr$edge)) next
    tree_id <- sub("_mc[0-9]+$", "", tr$tip.label[1])
    for (nd in sort(unique(tr$edge[, 1]))) {
      clade <- tryCatch(ape::extract.clade(tr, nd), error = function(e) NULL)
      if (is.null(clade) || is.null(clade$tip.label)) next
      rows[[length(rows) + 1L]] <- data.table(
        tree_id = tree_id, tree_index = ti, Node = paste0("Node_", nd),
        n_tips = length(clade$tip.label), Barcode = clade$tip.label)
    }
  }
  if (length(rows)) subtrees <- rbindlist(rows)
}
fwrite(subtrees, file.path(EX, "SpatialInferCNV_subtrees.csv"))
say("subtree rows: %d", nrow(subtrees))

# ------------------------------------------------------------------ arm-level CNV
arm_matrix <- function(M) {
  mat <- vapply(arms, function(a) cmean(M[go$arm == a & !is.na(go$arm), , drop = FALSE]),
                numeric(ncol(M)))
  # vapply is units x arms; reshaping it as arms x units scrambles the values.
  matrix(mat, nrow = ncol(M), ncol = length(arms), dimnames = list(colnames(M), arms))
}
A_pre <- arm_matrix(M_pre); A_den <- arm_matrix(M_den)
fwrite(data.frame(metacell_id = rownames(A_pre), A_pre, check.names = FALSE),
       file.path(EX, "arm_cnv_pre_denoise.csv.gz"), compress = "gzip")
fwrite(data.frame(metacell_id = rownames(A_den), A_den, check.names = FALSE),
       file.path(EX, "arm_cnv_denoised.csv.gz"), compress = "gzip")
say("wrote arm CNV matrices (%d arms x %d units)", length(arms), ncol(A_pre))

# ------------------------------------------------------------------ target-chr gene matrices
tchr_genes <- common_genes[go$chr == target_chr]
write_gene_mat <- function(M, fname) {
  sub <- M[tchr_genes, , drop = FALSE]
  fwrite(data.frame(gene = tchr_genes, sub, check.names = FALSE),
         file.path(EX, fname), compress = "gzip")
}
write_gene_mat(M_pre, "targetchr_genes_pre_denoise.csv.gz")
write_gene_mat(M_den, "targetchr_genes_denoised.csv.gz")
write_gene_mat(M_hmm, "targetchr_genes_hmm.csv.gz")
# Backward-compatible chr9 naming when the target is chr9
if (target_chr == "chr9") {
  file.copy(file.path(EX, "targetchr_genes_pre_denoise.csv.gz"),
            file.path(EX, "chr9_genes_pre_denoise.csv.gz"), overwrite = TRUE)
  file.copy(file.path(EX, "targetchr_genes_denoised.csv.gz"),
            file.path(EX, "chr9_genes_denoised.csv.gz"), overwrite = TRUE)
  file.copy(file.path(EX, "targetchr_genes_hmm.csv.gz"),
            file.path(EX, "chr9_genes_hmm_i6.csv.gz"), overwrite = TRUE)
}

retained <- data.frame(
  gene = tchr_genes,
  chr = go[tchr_genes, "chr"],
  start = go[tchr_genes, "start"],
  end = go[tchr_genes, "stop"],
  arm = sub(paste0("^", target_chr), "", go[tchr_genes, "arm"]),
  in_target_region = tchr_genes %in% common_genes[m_region],
  in_core_genes = tchr_genes %in% core_genes
)
fwrite(retained, file.path(EX, "retained_targetchr_genes.csv"))
fwrite(retained, file.path(EX, "retained_chr9_genes.csv"))   # name used by Stage 3

# ------------------------------------------------------------------ per-unit summary
g_expr <- function(g, M) if (g %in% common_genes) M[g, ] else rep(NA_real_, ncol(M))
summary_df <- data.frame(
  metacell_id           = colnames(M_den),
  group_name            = grp_of_col,
  is_reference          = is_ref,
  infercnv_subcluster   = unname(sc_of_col[colnames(M_den)]),
  chr9p_cnv_pre         = cmean(M_pre[m_p, , drop = FALSE]),
  chr9q_cnv_pre         = cmean(M_pre[m_q, , drop = FALSE]),
  chr9p21_cnv_pre       = cmean(M_pre[m_region, , drop = FALSE]),
  chr9p_flank_cnv_pre   = cmean(M_pre[m_p_flank, , drop = FALSE]),
  n_target_genes       = sum(m_region),
  n_flank_genes        = sum(m_p_flank),
  pre_denoise_available = !is.na(pre_file),
  chr9p_cnv_den         = cmean(M_den[m_p, , drop = FALSE]),
  chr9q_cnv_den         = cmean(M_den[m_q, , drop = FALSE]),
  chr9p21_cnv_den       = cmean(M_den[m_region, , drop = FALSE]),
  hmm_9p21_mean_state   = cmean(M_hmm[m_region, , drop = FALSE]),
  hmm_9p21_loss_frac    = cmean((M_hmm[m_region, , drop = FALSE] < 3) * 1.0),
  hmm_9p_loss_frac      = cmean((M_hmm[m_p, , drop = FALSE] < 3) * 1.0),
  genome_cnv_burden_pre = cmean((M_pre - 1)^2),
  genome_cnv_burden_den = cmean((M_den - 1)^2),
  stringsAsFactors = FALSE
)
core_gene_cols <- list()
for (g in core_genes) {
  nm <- paste0(g, "_cnv_pre")
  summary_df[[nm]] <- g_expr(g, M_pre)
  core_gene_cols[[nm]] <- TRUE
}
fwrite(summary_df, file.path(EX, "metacell_cnv_summary.csv"))

# ------------------------------------------------------------------ ROI-level summary
obs_df <- summary_df[!summary_df$is_reference, , drop = FALSE]
if (nrow(obs_df) > 0) {
  agg <- as.data.table(obs_df)[, .(
    n_metacells = .N,
    n_subclusters = uniqueN(infercnv_subcluster, na.rm = TRUE),
    chr9p21_cnv_pre = mean(chr9p21_cnv_pre, na.rm = TRUE),
    chr9p21_cnv_den = mean(chr9p21_cnv_den, na.rm = TRUE),
    chr9p_cnv_pre = mean(chr9p_cnv_pre, na.rm = TRUE),
    chr9p_cnv_den = mean(chr9p_cnv_den, na.rm = TRUE),
    hmm_9p21_loss_frac = mean(hmm_9p21_loss_frac, na.rm = TRUE),
    genome_cnv_burden_pre = mean(genome_cnv_burden_pre, na.rm = TRUE)
  ), by = .(roi_id = group_name)]
  setorder(agg, chr9p21_cnv_pre)
  agg[, rank_chr9p21 := seq_len(.N)]
  fwrite(agg, file.path(EX, "roi_level_summary.csv"))
  roi_rows <- nrow(agg)
} else {
  fwrite(data.frame(roi_id = character()), file.path(EX, "roi_level_summary.csv"))
  roi_rows <- 0L
}
say("ROI-level summary rows: %d", roi_rows)

# ------------------------------------------------------------------ manifest / session / SUCCESS
dat_files <- list.files(out_dir, pattern = "(HMM_CNV_predictions|pred_cnv_(regions|genes)).*\\.dat$",
                        full.names = TRUE)
for (f in dat_files) file.copy(f, file.path(EX, basename(f)), overwrite = TRUE)
writeLines(capture.output(sessionInfo()), file.path(EX, "sessionInfo.txt"))

elapsed_min <- as.numeric(difftime(Sys.time(), T0, units = "mins"))
succ <- c(
  sprintf("SUCCESS %s", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
  sprintf("elapsed_min_incl_extraction = %.2f", elapsed_min),
  sprintf("pre_denoise_object = %s", ifelse(is.na(pre_file), "<none>", basename(pre_file))),
  sprintf("hmm_object = %s", ifelse(is.na(hmm_file), "<none>", basename(hmm_file))),
  sprintf("n_genes_retained = %d", length(common_genes)),
  sprintf("n_targetchr_genes = %d", length(tchr_genes)),
  sprintf("n_targetP_genes = %d", sum(m_p)),
  sprintf("n_region_genes = %d", sum(m_region)),
  sprintf("region_genes = %s", paste(common_genes[m_region], collapse = ",")),
  sprintf("n_units = %d", ncol(M_den)),
  sprintf("n_subclusters = %d", n_subclusters),
  sprintf("subtree_rows = %d", nrow(subtrees))
)
writeLines(succ, file.path(EX, "SUCCESS"))
say("DONE. wrote extracted/ + SUCCESS (%.1f min)", elapsed_min)
