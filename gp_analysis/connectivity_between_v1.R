# connectivity_between_ver.R
# Description: Between-network connectivity analysis
# Input:
#   - AD_subjects_QCpair.csv
#   - CN_matched_subjects_QCpair.csv
#   - atlas-Schaefer2018Combined_dseg.tsv
#   - pipeline directory with TSV matrices
# Output:
#   - between_network_output_summary.csv
## Usage:
##   Rscript connectivity_between_ver.R pipeline-noConfounds_iteration-001
##############################################

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript connectivity_between_ver.R <pipeline_directory>")
}

pipeline_dir <- args[1]                      # e.g. "pipeline-noConfounds_iteration-001"
pipeline_dir <- sub("/+$", "", pipeline_dir) # strip trailing slash if present
pipeline_name <- basename(pipeline_dir)

cat("Working directory:", getwd(), "\n")
cat("Using pipeline directory:", pipeline_dir, "\n")

## ---- Relative file paths (no absolute paths) ----
ad_fp    <- "AD_subjects_QCpair.csv"
cn_fp    <- "CN_matched_subjects_QCpair.csv"
atlas_fp <- "atlas-Schaefer2018Combined_dseg.tsv"

if (!file.exists(ad_fp))       stop("Cannot find ", ad_fp)
if (!file.exists(cn_fp))       stop("Cannot find ", cn_fp)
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

net_nodes <- list(
  DMN = dmn_nodes,
  DAN = dan_nodes,
  FPN = fpn_nodes,
  LIM = lim_nodes,
  VAN = van_nodes,
  VIS = vis_nodes,
  SOM = som_nodes
)

## === Subject lists ===
AD_subjects <- read.csv(ad_fp, stringsAsFactors = FALSE)$MR.ID
CN_subjects <- read.csv(cn_fp, stringsAsFactors = FALSE)$MR.ID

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
## Between-network extraction (generic)
##############################################

## === main BETWEEN-NETWORK FUNCTION (match only sub-OAS...; ignore session) ===
get_between_block <- function(mrid, nodes_A, nodes_B, label_A = "A", label_B = "B") {
  ids <- parse_mrid(mrid)

  ## Match only the subject ID; ignore ses (each subject appears once per pipeline)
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
  mat <- read_matrix_from_file(fp)

  needed <- max(c(nodes_A, nodes_B))
  if (is.null(mat) || needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] %s -> matrix is %s x %s; need >= %d (file: %s) for %s-%s",
                    mrid,
                    if (is.null(mat)) "NA" else as.character(nrow(mat)),
                    if (is.null(mat)) "NA" else as.character(ncol(mat)),
                    needed,
                    basename(fp),
                    label_A, label_B))
    return(NULL)
  }

  ## Cross-block: A rows × B cols
  mat[nodes_A, nodes_B, drop = FALSE]
}

##############################################
## Mean connectivity helpers (between-network)
##############################################

mean_between_conn <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  mean(as.vector(m), na.rm = TRUE)
}

mean_between_conn_z <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  vals <- as.vector(m)
  ## clamp to avoid Inf from atanh(±1)
  vals <- pmin(pmax(vals, -0.999999), 0.999999)
  mean(atanh(vals), na.rm = TRUE)
}

##############################################
## Pairwise between-network analysis
##############################################

net_names <- names(net_nodes)
pairs_df <- t(combn(net_names, 2))  # all unique pairs

## Output file (one file for all pairs, one row per pair per pipeline)
out_csv <- "between_network_output_summary.csv"

all_rows <- vector("list", nrow(pairs_df))

for (i in seq_len(nrow(pairs_df))) {

  netA <- pairs_df[i, 1]
  netB <- pairs_df[i, 2]

  cat("\n========================================\n")
  cat("Pair:", netA, "vs", netB, "\n")
  cat("========================================\n")

  nodes_A <- net_nodes[[netA]]
  nodes_B <- net_nodes[[netB]]

  ## --- Extract blocks for subjects ---
  get_pair_block <- function(mrid) {
    get_between_block(mrid, nodes_A, nodes_B, label_A = netA, label_B = netB)
  }

  ad_block <- setNames(lapply(AD_subjects, get_pair_block), AD_subjects)
  cn_block <- setNames(lapply(CN_subjects, get_pair_block), CN_subjects)

  ad_miss <- names(ad_block)[sapply(ad_block, is.null)]
  cn_miss <- names(cn_block)[sapply(cn_block, is.null)]

  cat("Missing AD", sprintf("%s-%s", netA, netB), "blocks (n):", length(ad_miss), "\n")
  cat("Missing CN", sprintf("%s-%s", netA, netB), "blocks (n):", length(cn_miss), "\n")

  ## --- RAW r ---
  ad_mean <- sapply(ad_block, mean_between_conn)
  cn_mean <- sapply(cn_block, mean_between_conn)

  pair_df <- rbind(
    data.frame(group = "AD", id = names(ad_mean), mean_raw = ad_mean),
    data.frame(group = "CN", id = names(cn_mean), mean_raw = cn_mean)
  )
  pair_df <- subset(pair_df, !is.na(mean_raw))

  if (nrow(pair_df) < 2 || length(unique(pair_df$group)) < 2) {
    message(sprintf("[SKIP] %s-%s -> insufficient data after NA removal", netA, netB))
    next
  }

  t_res_raw <- t.test(mean_raw ~ group, data = pair_df)

  ad_vals_raw <- pair_df$mean_raw[pair_df$group == "AD"]
  cn_vals_raw <- pair_df$mean_raw[pair_df$group == "CN"]

  n_AD_raw    <- length(ad_vals_raw)
  n_CN_raw    <- length(cn_vals_raw)
  mean_AD_raw <- mean(ad_vals_raw)
  mean_CN_raw <- mean(cn_vals_raw)
  sd_AD_raw   <- sd(ad_vals_raw)
  sd_CN_raw   <- sd(cn_vals_raw)

  sd_pooled_raw <- sqrt(((n_AD_raw - 1) * sd_AD_raw^2 + (n_CN_raw - 1) * sd_CN_raw^2) /
                          (n_AD_raw + n_CN_raw - 2))
  cohens_d_raw <- (mean_AD_raw - mean_CN_raw) / sd_pooled_raw

  ## --- Fisher z ---
  ad_z <- sapply(ad_block, mean_between_conn_z)
  cn_z <- sapply(cn_block, mean_between_conn_z)

  pair_df_z <- rbind(
    data.frame(group = "AD", id = names(ad_z), mean_z = ad_z),
    data.frame(group = "CN", id = names(cn_z), mean_z = cn_z)
  )
  pair_df_z <- subset(pair_df_z, !is.na(mean_z))

  t_res_z <- t.test(mean_z ~ group, data = pair_df_z)

  ad_vals_z <- pair_df_z$mean_z[pair_df_z$group == "AD"]
  cn_vals_z <- pair_df_z$mean_z[pair_df_z$group == "CN"]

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

  ## --- One-row summary for this pair ---
  summary_df <- data.frame(
    pipeline_iteration = pipeline_name,
    network_A = netA,
    network_B = netB,

    n_AD_raw     = n_AD_raw,
    mean_AD_raw  = mean_AD_raw,
    sd_AD_raw    = sd_AD_raw,
    n_CN_raw     = n_CN_raw,
    mean_CN_raw  = mean_CN_raw,
    sd_CN_raw    = sd_CN_raw,
    t_raw        = unname(t_res_raw$statistic),
    df_raw       = unname(t_res_raw$parameter),
    p_raw        = t_res_raw$p.value,
    cohens_d_raw = cohens_d_raw,

    n_AD_z       = n_AD_z,
    mean_AD_z    = mean_AD_z,
    sd_AD_z      = sd_AD_z,
    mean_AD_z_r  = mean_AD_z_r,
    n_CN_z       = n_CN_z,
    mean_CN_z    = mean_CN_z,
    sd_CN_z      = sd_CN_z,
    mean_CN_z_r  = mean_CN_z_r,
    t_z          = unname(t_res_z$statistic),
    df_z         = unname(t_res_z$parameter),
    p_z          = t_res_z$p.value,
    cohens_d_z   = cohens_d_z
  )

  all_rows[[i]] <- summary_df
}

## Bind rows (skip NULLs)
final_df <- do.call(rbind, all_rows[!sapply(all_rows, is.null)])

if (is.null(final_df) || nrow(final_df) == 0) {
  stop("No pairwise results were produced (all pairs skipped or missing).")
}

## Write / append
if (!file.exists(out_csv)) {
  write.csv(final_df, out_csv, row.names = FALSE)
} else {
  write.table(final_df, out_csv, sep = ",", row.names = FALSE,
              col.names = FALSE, append = TRUE)
}

cat("\nDone. Wrote/updated:", out_csv, "\n")
