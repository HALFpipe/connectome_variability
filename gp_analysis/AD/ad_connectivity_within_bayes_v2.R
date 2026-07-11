##############################################
## Usage:
##   Rscript ad_connectivity_within_bayes_v2.R pipeline-noConfounds_iteration-001
##############################################

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript ad_connectivity_within_bayes_v2.R <pipeline_directory>")
}

pipeline_dir <- args[1]                      # e.g. "pipeline-noConfounds_iteration-001"
pipeline_dir <- sub("/+$", "", pipeline_dir) # strip trailing slash if present
pipeline_name <- basename(pipeline_dir)

cat("Working directory:", getwd(), "\n")
cat("Using pipeline directory:", pipeline_dir, "\n")

## ---- Relative file paths (no absolute paths) ----
subjects_fp <- "oasis_subjects.csv"
atlas_fp    <- "atlas-Schaefer2018Combined_dseg.tsv"

if (!file.exists(subjects_fp)) stop("Cannot find ", subjects_fp)
if (!dir.exists(pipeline_dir)) stop("Cannot find pipeline directory ", pipeline_dir)
if (!file.exists(atlas_fp))    stop("Cannot find ", atlas_fp)

## === Load atlas ===
atlas <- read.table(atlas_fp,
                    header = FALSE, sep = "\t",
                    stringsAsFactors = FALSE,
                    col.names = c("id", "name"))

names17 <- atlas$name

## === Schaefer 400 × 17 network node indices ===
dmn_nodes <- atlas$id[which(grepl("Default|DMN", names17, ignore.case = TRUE))]
dan_nodes <- atlas$id[which(grepl("DorsAttn", names17, ignore.case = TRUE))]
fpn_nodes <- atlas$id[which(grepl("Cont", names17, ignore.case = TRUE))]
lim_nodes <- atlas$id[which(grepl("Limbic", names17, ignore.case = TRUE))]
van_nodes <- atlas$id[which(grepl("SalVentAttn", names17, ignore.case = TRUE))]
vis_nodes <- atlas$id[which(grepl("Vis", names17, ignore.case = TRUE))]
som_nodes <- atlas$id[which(grepl("SomMot", names17, ignore.case = TRUE))]
tmp_nodes <- atlas$id[which(grepl("TempPar", names17, ignore.case = TRUE))]

## === DMN (anterior / posterior) node indices ===
dmn_ant_idx <- which(
  grepl("Default", names17, ignore.case = TRUE) &
    grepl("PFCm|PFCd|PFCl|PFCv", names17)
)
dmn_ant <- atlas$id[dmn_ant_idx]

dmn_post_idx <- which(
  grepl("Default", names17, ignore.case = TRUE) &
    grepl("pCunPCC|Rsp|PHC", names17)
)
dmn_post <- atlas$id[dmn_post_idx]

## === DMN (mPFC / PCC) node indices ===
dmn_mpfc_idx <- which(
  grepl("Default", names17, ignore.case = TRUE) &
    grepl("PFCm", names17)
)
dmn_mpfc <- atlas$id[dmn_mpfc_idx]

dmn_pcc_idx <- which(
  grepl("Default", names17, ignore.case = TRUE) &
    grepl("pCunPCC", names17)
)
dmn_pcc <- atlas$id[dmn_pcc_idx]

## === Subject lists ===
subjects <- read.csv(subjects_fp, stringsAsFactors = FALSE)
required_subject_cols <- c("diagnosis", "MR.ID")
missing_subject_cols <- setdiff(required_subject_cols, names(subjects))
if (length(missing_subject_cols)) {
  stop("Missing columns in ", subjects_fp, ": ", paste(missing_subject_cols, collapse = ", "))
}

subjects$diagnosis <- tolower(subjects$diagnosis)
AD_subjects <- subjects$MR.ID[subjects$diagnosis == "ad"]
CN_subjects <- subjects$MR.ID[subjects$diagnosis == "cn"]

cat("N AD subjects:", length(AD_subjects), "\n")
cat("N CN subjects:", length(CN_subjects), "\n")

## === Helper to parse MR.ID and extract subject + session ===
parse_mrid <- function(mrid) {
  list(
    subj = sub("_MR_.*$", "", mrid),
    ses  = sub("^.*_MR_(d[0-9]+)$", "\\1", mrid)
  )
}

##############################################
## TSV directory handling
##############################################

## List all TSVs directly under pipeline_dir
tsv_files <- list.files(pipeline_dir, pattern = "\\.tsv$", full.names = TRUE)
if (!length(tsv_files)) stop("No .tsv files found under: ", pipeline_dir)

## Basenames for pattern matching (subject id is encoded in filename)
tsv_base <- basename(tsv_files)

## Read one TSV into a numeric matrix
read_matrix_from_file <- function(fp) {
  m <- tryCatch(
    as.matrix(read.delim(fp, header = FALSE, sep = "\t")),
    error = function(e) {
      message(sprintf("[READ ERR] %s -> %s", basename(fp), e$message))
      return(NULL)
    }
  )
  if (is.null(m)) return(NULL)
  suppressWarnings(mode(m) <- "numeric")
  m
}

##############################################
## Generic subject TSV lookup (match only sub-OAS...; ignore session)
##############################################
get_subject_matrix <- function(mrid) {
  ids <- parse_mrid(mrid)
  patt <- sprintf("sub-%s.*\\.tsv$", ids$subj)
  hits <- grep(patt, tsv_base, ignore.case = TRUE)

  if (!length(hits)) {
    message(sprintf("[MISS] %s -> no TSV found for subject sub-%s (pattern: %s)",
                    mrid, ids$subj, patt))
    return(NULL)
  }
  if (length(hits) > 1) {
    message(sprintf("[MULTI] %s -> %d TSVs match subject sub-%s; taking first:\n  %s",
                    mrid, length(hits), ids$subj, tsv_base[hits[1]]))
  }

  fp  <- tsv_files[hits[1]]
  read_matrix_from_file(fp)
}

##############################################
## Helpers: within-network and between-block extraction
##############################################
get_within_block <- function(mrid, nodes, label = "NET") {
  mat <- get_subject_matrix(mrid)
  if (is.null(mat)) return(NULL)

  needed <- max(nodes)
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] %s -> matrix is %s x %s; need >= %d for %s",
                    mrid, as.character(nrow(mat)), as.character(ncol(mat)),
                    needed, label))
    return(NULL)
  }
  mat[nodes, nodes, drop = FALSE]
}

get_between_block <- function(mrid, nodes_A, nodes_B, label = "A-B") {
  mat <- get_subject_matrix(mrid)
  if (is.null(mat)) return(NULL)

  needed <- max(c(nodes_A, nodes_B))
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] %s -> matrix is %s x %s; need >= %d for %s",
                    mrid, as.character(nrow(mat)), as.character(ncol(mat)),
                    needed, label))
    return(NULL)
  }
  mat[nodes_A, nodes_B, drop = FALSE]
}

##############################################
## Mean connectivity helpers
##############################################
mean_within_conn <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  vals <- m[upper.tri(m, diag = FALSE)]
  mean(vals, na.rm = TRUE)
}

mean_within_conn_z <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  vals <- m[upper.tri(m, diag = FALSE)]
  vals <- pmin(pmax(vals, -0.999999), 0.999999) # clamp
  mean(atanh(vals), na.rm = TRUE)
}

mean_between_conn <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  mean(as.vector(m), na.rm = TRUE)
}

mean_between_conn_z <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  vals <- as.vector(m)
  vals <- pmin(pmax(vals, -0.999999), 0.999999)  # clamp
  mean(atanh(vals), na.rm = TRUE)
}

##############################################
## Bayes Factor helper (two-sample BF10)
##############################################
bf10_ttest <- function(vals_AD, vals_CN, rscale = 0.707) {
  if (!requireNamespace("BayesFactor", quietly = TRUE)) {
    stop("Package 'BayesFactor' is required. Install it with: install.packages('BayesFactor')")
  }

  x <- vals_AD[is.finite(vals_AD)]
  y <- vals_CN[is.finite(vals_CN)]
  if (length(x) < 2 || length(y) < 2) return(NA_real_)

  bf_obj <- BayesFactor::ttestBF(x = x, y = y, paired = FALSE, rscale = rscale)

  ## extractBF can return either a data.frame-like object or an atomic vector
  bf_ex <- BayesFactor::extractBF(bf_obj, onlybf = TRUE)

  ## Robustly get the BF10 number
  bf10 <- suppressWarnings(as.numeric(bf_ex[1]))
  if (!is.finite(bf10)) return(NA_real_)
  bf10
}

##############################################
## One-run analysis wrapper: returns ONE summary row
## (Only change: p-values -> BF10)
##############################################
run_analysis <- function(network_label, ad_list, cn_list, mean_fun_raw, mean_fun_z) {

  ## --- RAW ---
  ad_raw <- sapply(ad_list, mean_fun_raw)
  cn_raw <- sapply(cn_list, mean_fun_raw)

  df_raw <- rbind(
    data.frame(group = "AD", id = names(ad_raw), val = ad_raw),
    data.frame(group = "CN", id = names(cn_raw), val = cn_raw)
  )
  df_raw <- subset(df_raw, !is.na(val))

  if (nrow(df_raw) < 4 || length(unique(df_raw$group)) < 2) {
    message(sprintf("[SKIP] %s -> insufficient RAW data after NA removal", network_label))
    return(NULL)
  }

  ad_vals_raw <- df_raw$val[df_raw$group == "AD"]
  cn_vals_raw <- df_raw$val[df_raw$group == "CN"]

  n_AD_raw    <- length(ad_vals_raw)
  n_CN_raw    <- length(cn_vals_raw)
  mean_AD_raw <- mean(ad_vals_raw)
  mean_CN_raw <- mean(cn_vals_raw)
  sd_AD_raw   <- sd(ad_vals_raw)
  sd_CN_raw   <- sd(cn_vals_raw)

  sd_pooled_raw <- sqrt(((n_AD_raw - 1) * sd_AD_raw^2 + (n_CN_raw - 1) * sd_CN_raw^2) /
                          (n_AD_raw + n_CN_raw - 2))
  cohens_d_raw <- (mean_AD_raw - mean_CN_raw) / sd_pooled_raw

  bf10_raw <- bf10_ttest(ad_vals_raw, cn_vals_raw)

  ## --- Z ---
  ad_z <- sapply(ad_list, mean_fun_z)
  cn_z <- sapply(cn_list, mean_fun_z)

  df_z <- rbind(
    data.frame(group = "AD", id = names(ad_z), val = ad_z),
    data.frame(group = "CN", id = names(cn_z), val = cn_z)
  )
  df_z <- subset(df_z, !is.na(val))

  if (nrow(df_z) < 4 || length(unique(df_z$group)) < 2) {
    message(sprintf("[SKIP] %s -> insufficient Z data after NA removal", network_label))
    return(NULL)
  }

  ad_vals_z <- df_z$val[df_z$group == "AD"]
  cn_vals_z <- df_z$val[df_z$group == "CN"]

  n_AD_z    <- length(ad_vals_z)
  n_CN_z    <- length(cn_vals_z)
  mean_AD_z <- mean(ad_vals_z)
  mean_CN_z <- mean(cn_vals_z)
  sd_AD_z   <- sd(ad_vals_z)
  sd_CN_z   <- sd(cn_vals_z)

  sd_pooled_z <- sqrt(((n_AD_z - 1) * sd_AD_z^2 + (n_CN_z - 1) * sd_CN_z^2) /
                        (n_AD_z + n_CN_z - 2))
  cohens_d_z <- (mean_AD_z - mean_CN_z) / sd_pooled_z

  mean_AD_z_r <- tanh(mean_AD_z)
  mean_CN_z_r <- tanh(mean_CN_z)

  bf10_z <- bf10_ttest(ad_vals_z, cn_vals_z)

  data.frame(
    pipeline_iteration = pipeline_name,
    network = network_label,

    n_AD_raw      = n_AD_raw,
    mean_AD_raw   = mean_AD_raw,
    sd_AD_raw     = sd_AD_raw,
    n_CN_raw      = n_CN_raw,
    mean_CN_raw   = mean_CN_raw,
    sd_CN_raw     = sd_CN_raw,
    BF10_raw      = bf10_raw,
    cohens_d_raw  = cohens_d_raw,

    n_AD_z        = n_AD_z,
    mean_AD_z     = mean_AD_z,
    sd_AD_z       = sd_AD_z,
    mean_AD_z_r   = mean_AD_z_r,
    n_CN_z        = n_CN_z,
    mean_CN_z     = mean_CN_z,
    sd_CN_z       = sd_CN_z,
    mean_CN_z_r   = mean_CN_z_r,
    BF10_z        = bf10_z,
    cohens_d_z    = cohens_d_z
  )
}

##############################################
## Run all analyses and write ONE output CSV
##############################################
out_csv <- "within_network_output_summary_bayes.csv"
all_rows <- list()

## --- DMN ---
cat("\n========== DMN ==========\n")
ad_dmn <- setNames(lapply(AD_subjects, get_within_block, nodes = dmn_nodes, label = "dmn"), AD_subjects)
cn_dmn <- setNames(lapply(CN_subjects, get_within_block, nodes = dmn_nodes, label = "dmn"), CN_subjects)
all_rows[["dmn"]] <- run_analysis("dmn", ad_dmn, cn_dmn, mean_within_conn, mean_within_conn_z)

## --- DAN ---
cat("\n========== DAN ==========\n")
ad_dan <- setNames(lapply(AD_subjects, get_within_block, nodes = dan_nodes, label = "dan"), AD_subjects)
cn_dan <- setNames(lapply(CN_subjects, get_within_block, nodes = dan_nodes, label = "dan"), CN_subjects)
all_rows[["dan"]] <- run_analysis("dan", ad_dan, cn_dan, mean_within_conn, mean_within_conn_z)

## --- FPN ---
cat("\n========== FPN ==========\n")
ad_fpn <- setNames(lapply(AD_subjects, get_within_block, nodes = fpn_nodes, label = "fpn"), AD_subjects)
cn_fpn <- setNames(lapply(CN_subjects, get_within_block, nodes = fpn_nodes, label = "fpn"), CN_subjects)
all_rows[["fpn"]] <- run_analysis("fpn", ad_fpn, cn_fpn, mean_within_conn, mean_within_conn_z)

## --- LIM ---
cat("\n========== LIM ==========\n")
ad_lim <- setNames(lapply(AD_subjects, get_within_block, nodes = lim_nodes, label = "lim"), AD_subjects)
cn_lim <- setNames(lapply(CN_subjects, get_within_block, nodes = lim_nodes, label = "lim"), CN_subjects)
all_rows[["lim"]] <- run_analysis("lim", ad_lim, cn_lim, mean_within_conn, mean_within_conn_z)

## --- VAN ---
cat("\n========== VAN ==========\n")
ad_van <- setNames(lapply(AD_subjects, get_within_block, nodes = van_nodes, label = "van"), AD_subjects)
cn_van <- setNames(lapply(CN_subjects, get_within_block, nodes = van_nodes, label = "van"), CN_subjects)
all_rows[["van"]] <- run_analysis("van", ad_van, cn_van, mean_within_conn, mean_within_conn_z)

## --- VIS ---
cat("\n========== VIS ==========\n")
ad_vis <- setNames(lapply(AD_subjects, get_within_block, nodes = vis_nodes, label = "vis"), AD_subjects)
cn_vis <- setNames(lapply(CN_subjects, get_within_block, nodes = vis_nodes, label = "vis"), CN_subjects)
all_rows[["vis"]] <- run_analysis("vis", ad_vis, cn_vis, mean_within_conn, mean_within_conn_z)

## --- SOM (SomMot / Somatomotor) ---
cat("\n========== SOM ==========\n")
ad_som <- setNames(lapply(AD_subjects, get_within_block, nodes = som_nodes, label = "som"), AD_subjects)
cn_som <- setNames(lapply(CN_subjects, get_within_block, nodes = som_nodes, label = "som"), CN_subjects)
all_rows[["som"]] <- run_analysis("som", ad_som, cn_som, mean_within_conn, mean_within_conn_z)

## --- TMP ---
cat("\n========== TMP ==========\n")
ad_tmp <- setNames(lapply(AD_subjects, get_within_block, nodes = tmp_nodes, label = "tmp"), AD_subjects)
cn_tmp <- setNames(lapply(CN_subjects, get_within_block, nodes = tmp_nodes, label = "tmp"), CN_subjects)
all_rows[["tmp"]] <- run_analysis("tmp", ad_tmp, cn_tmp, mean_within_conn, mean_within_conn_z)

## --- DMN anterior-posterior (between-block) ---
cat("\n======= DMN_ANTPOST =======\n")
ad_ap <- setNames(lapply(AD_subjects, get_between_block, nodes_A = dmn_ant, nodes_B = dmn_post, label = "dmn_antpost"), AD_subjects)
cn_ap <- setNames(lapply(CN_subjects, get_between_block, nodes_A = dmn_ant, nodes_B = dmn_post, label = "dmn_antpost"), CN_subjects)
all_rows[["dmn_antpost"]] <- run_analysis("dmn_antpost", ad_ap, cn_ap, mean_between_conn, mean_between_conn_z)

## --- DMN mPFC-PCC (between-block) ---
cat("\n====== DMN_MPFC_PCC ======\n")
ad_mp <- setNames(lapply(AD_subjects, get_between_block, nodes_A = dmn_mpfc, nodes_B = dmn_pcc, label = "dmn_mpfc_pcc"), AD_subjects)
cn_mp <- setNames(lapply(CN_subjects, get_between_block, nodes_A = dmn_mpfc, nodes_B = dmn_pcc, label = "dmn_mpfc_pcc"), CN_subjects)
all_rows[["dmn_mpfc_pcc"]] <- run_analysis("dmn_mpfc_pcc", ad_mp, cn_mp, mean_between_conn, mean_between_conn_z)

## Bind rows (skip NULLs)
final_df <- do.call(rbind, all_rows[!sapply(all_rows, is.null)])

if (is.null(final_df) || nrow(final_df) == 0) {
  stop("No within-network results were produced (all analyses skipped or missing).")
}

write.csv(final_df, out_csv, row.names = FALSE)
cat("\nDone. Wrote:", out_csv, "\n")
