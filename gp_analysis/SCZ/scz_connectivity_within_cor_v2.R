# scz_connectivity_within_cor_v2.R
# Description: within-network correlation analysis for SCZ clinical severity
# Input:
#   - participants.tsv
#   - sans.tsv
#   - saps.tsv
#   - atlas-Schaefer2018Combined_dseg.tsv
#   - pipeline directory with TSV matrices
# Output:
#   - within_network_correlation_scz_summary.csv
##############################################
## Usage:
##   Rscript scz_connectivity_within_cor_v2.R pipeline-Wang2023Simple_repetition-002
##   Rscript scz_connectivity_within_cor_v2.R /mnt/datanas/mahan/snellius/scz/all_tsv/pipeline-Wang2023Simple_repetition-002
##############################################

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript scz_connectivity_within_cor_v2.R <pipeline_directory_or_name>")
}

pipeline_root <- "/mnt/datanas/mahan/snellius/scz/all_tsv"
pipeline_arg <- sub("/+$", "", args[1])
pipeline_dir <- pipeline_arg

if (!dir.exists(pipeline_dir)) {
  candidate <- file.path(pipeline_root, basename(pipeline_arg))
  if (dir.exists(candidate)) {
    pipeline_dir <- candidate
  }
}

pipeline_name <- basename(pipeline_dir)

cat("Working directory:", getwd(), "\n")
cat("Using pipeline directory:", pipeline_dir, "\n")

## ---- Relative SCZ files ----
participants_fp <- "participants.tsv"
sans_fp <- "sans.tsv"
saps_fp <- "saps.tsv"
atlas_fp <- "atlas-Schaefer2018Combined_dseg.tsv"
if (!file.exists(atlas_fp) && file.exists("atlas-Schaefer2018Combined-dseg.tsv")) {
  atlas_fp <- "atlas-Schaefer2018Combined-dseg.tsv"
}

if (!file.exists(participants_fp)) stop("Cannot find ", participants_fp)
if (!file.exists(sans_fp))         stop("Cannot find ", sans_fp)
if (!file.exists(saps_fp))         stop("Cannot find ", saps_fp)
if (!dir.exists(pipeline_dir))     stop("Cannot find pipeline directory ", pipeline_dir)
if (!file.exists(atlas_fp))        stop("Cannot find atlas file")

##############################################
## Load atlas and define SCZ regions
##############################################

atlas <- read.table(atlas_fp,
                    header = FALSE, sep = "\t",
                    stringsAsFactors = FALSE,
                    col.names = c("id", "name"))

names17 <- atlas$name
schaefer_idx <- atlas$id <= 400

## === Schaefer 400 x 17 network node indices ===
dmn_nodes <- atlas$id[which(schaefer_idx & grepl("Default|DMN", names17, ignore.case = TRUE))]
dan_nodes <- atlas$id[which(schaefer_idx & grepl("DorsAttn", names17, ignore.case = TRUE))]
fpn_nodes <- atlas$id[which(schaefer_idx & grepl("Cont", names17, ignore.case = TRUE))]
lim_nodes <- atlas$id[which(schaefer_idx & grepl("Limbic", names17, ignore.case = TRUE))]
van_nodes <- atlas$id[which(schaefer_idx & grepl("SalVentAttn", names17, ignore.case = TRUE))]
vis_nodes <- atlas$id[which(schaefer_idx & grepl("Vis", names17, ignore.case = TRUE))]
som_nodes <- atlas$id[which(schaefer_idx & grepl("SomMot", names17, ignore.case = TRUE))]
tmp_nodes <- atlas$id[which(schaefer_idx & grepl("TempPar", names17, ignore.case = TRUE))]

## === SCZ-specific thalamus and cortical targets, kept from connectivity_cor_v1.R ===
thalamus_nodes <- atlas$id[which(grepl("Thalamus", names17, ignore.case = TRUE))]

## Sensory cortices: visual + somatomotor, including auditory parcels inside SomMotB_Aud.
sensory_nodes <- sort(unique(c(vis_nodes, som_nodes)))

## Prefrontal cortex: Schaefer parcels with PFC/OFC/frontal opercular/frontal medial labels.
prefrontal_nodes <- atlas$id[which(
  schaefer_idx &
    grepl("PFC|OFC|FrOper|FrMed", names17, ignore.case = TRUE)
)]

regions <- list(
  dmn = list(type = "within", nodes = dmn_nodes),
  dan = list(type = "within", nodes = dan_nodes),
  fpn = list(type = "within", nodes = fpn_nodes),
  lim = list(type = "within", nodes = lim_nodes),
  van = list(type = "within", nodes = van_nodes),
  vis = list(type = "within", nodes = vis_nodes),
  som = list(type = "within", nodes = som_nodes),
  tmp = list(type = "within", nodes = tmp_nodes),
  thalamus_sensory = list(type = "between", nodes_A = thalamus_nodes, nodes_B = sensory_nodes),
  thalamus_prefrontal = list(type = "between", nodes_A = thalamus_nodes, nodes_B = prefrontal_nodes)
)

for (nm in names(regions)) {
  rr <- regions[[nm]]
  if (rr$type == "within" && length(rr$nodes) < 2) {
    stop("Region ", nm, " has fewer than 2 nodes.")
  }
  if (rr$type == "between" && (length(rr$nodes_A) < 1 || length(rr$nodes_B) < 1)) {
    stop("Region ", nm, " has empty node set.")
  }
}

##############################################
## Participants, clinical scores, and covariates
##############################################

participants <- read.delim(participants_fp,
                           stringsAsFactors = FALSE,
                           check.names = FALSE,
                           na.strings = c("n/a", "NA", ""))
sans <- read.delim(sans_fp,
                   stringsAsFactors = FALSE,
                   check.names = FALSE,
                   na.strings = c("n/a", "NA", ""))
saps <- read.delim(saps_fp,
                   stringsAsFactors = FALSE,
                   check.names = FALSE,
                   na.strings = c("n/a", "NA", ""))

required_participant_cols <- c("participant_id", "diagnosis", "age", "gender", "ScannerSerialNumber")
missing_participant_cols <- setdiff(required_participant_cols, names(participants))
if (length(missing_participant_cols)) {
  stop("participants.tsv is missing required column(s): ",
       paste(missing_participant_cols, collapse = ", "))
}
if (!"participant_id" %in% names(sans)) stop("sans.tsv is missing participant_id")
if (!"participant_id" %in% names(saps)) stop("saps.tsv is missing participant_id")

sans_factor_cols <- grep("^factor_", names(sans), value = TRUE)
sans_global_cols <- grep("^global_", names(sans), value = TRUE)
saps_factor_cols <- grep("^factor_", names(saps), value = TRUE)
saps_global_cols <- grep("^global_", names(saps), value = TRUE)

if (!length(sans_factor_cols)) stop("No SANS factor columns found.")
if (!length(sans_global_cols)) stop("No SANS global columns found.")
if (!length(saps_factor_cols)) stop("No SAPS factor columns found.")
if (!length(saps_global_cols)) stop("No SAPS global columns found.")

to_numeric_cols <- function(df, cols) {
  for (cc in cols) df[[cc]] <- suppressWarnings(as.numeric(df[[cc]]))
  df
}

sans <- to_numeric_cols(sans, c(sans_factor_cols, sans_global_cols))
saps <- to_numeric_cols(saps, c(saps_factor_cols, saps_global_cols))

sans$sans_total_factor <- rowSums(sans[, sans_factor_cols, drop = FALSE], na.rm = FALSE)
sans$sans_total_global <- rowSums(sans[, sans_global_cols, drop = FALSE], na.rm = FALSE)
saps$saps_total_factor <- rowSums(saps[, saps_factor_cols, drop = FALSE], na.rm = FALSE)
saps$saps_total_global <- rowSums(saps[, saps_global_cols, drop = FALSE], na.rm = FALSE)

clinical <- merge(
  sans[, c("participant_id", "sans_total_factor", "sans_total_global")],
  saps[, c("participant_id", "saps_total_factor", "saps_total_global")],
  by = "participant_id",
  all = TRUE
)

clinical$psychosis_total <- clinical$sans_total_factor + clinical$saps_total_factor
clinical$psychosis_total_z <- as.numeric(scale(clinical$sans_total_factor)) +
  as.numeric(scale(clinical$saps_total_factor))

participants <- participants[participants$diagnosis == "SCHZ", ]
participants$subject_id <- sub("^sub-", "", participants$participant_id)
participants$age <- suppressWarnings(as.numeric(participants$age))
participants$gender <- factor(participants$gender)
participants$ScannerSerialNumber <- factor(participants$ScannerSerialNumber)

participants <- participants[
  !is.na(participants$participant_id) &
    !is.na(participants$subject_id) &
    !is.na(participants$age) &
    !is.na(participants$gender) &
    !is.na(participants$ScannerSerialNumber),
]

dat_clin <- merge(participants, clinical, by = "participant_id", all.x = TRUE)

score_names <- c(
  "sans_total_factor",
  "sans_total_global",
  "saps_total_factor",
  "saps_total_global",
  "psychosis_total",
  "psychosis_total_z"
)

cat("N SCHZ participants:", nrow(participants), "\n")
cat("SANS factor columns:", paste(sans_factor_cols, collapse = ", "), "\n")
cat("SANS global columns:", paste(sans_global_cols, collapse = ", "), "\n")
cat("SAPS factor columns:", paste(saps_factor_cols, collapse = ", "), "\n")
cat("SAPS global columns:", paste(saps_global_cols, collapse = ", "), "\n")

##############################################
## TSV directory handling
##############################################

tsv_files <- list.files(pipeline_dir, pattern = "\\.tsv$", full.names = TRUE)
if (!length(tsv_files)) stop("No .tsv files found under: ", pipeline_dir)

tsv_base <- basename(tsv_files)
matrix_cache <- new.env(parent = emptyenv())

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

get_subject_matrix <- function(subject_id) {
  cache_key <- as.character(subject_id)
  if (exists(cache_key, envir = matrix_cache, inherits = FALSE)) {
    return(get(cache_key, envir = matrix_cache, inherits = FALSE)$mat)
  }

  patt <- sprintf("^sub-%s(_|$)", subject_id)
  hits <- grep(patt, tsv_base, ignore.case = TRUE)

  if (!length(hits)) {
    assign(cache_key, list(mat = NULL), envir = matrix_cache)
    return(NULL)
  }
  if (length(hits) > 1) {
    message(sprintf("[MULTI] sub-%s -> %d TSVs match; taking first:\n  %s",
                    subject_id, length(hits), tsv_base[hits[1]]))
  }

  mat <- read_matrix_from_file(tsv_files[hits[1]])
  assign(cache_key, list(mat = mat), envir = matrix_cache)
  mat
}

##############################################
## Block extraction and Fisher-z means
##############################################

get_within_block <- function(subject_id, nodes, label = "NET") {
  mat <- get_subject_matrix(subject_id)
  if (is.null(mat)) return(NULL)

  needed <- max(nodes)
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] sub-%s -> matrix is %s x %s; need >= %d for %s",
                    subject_id, nrow(mat), ncol(mat), needed, label))
    return(NULL)
  }
  mat[nodes, nodes, drop = FALSE]
}

get_between_block <- function(subject_id, nodes_A, nodes_B, label = "A-B") {
  mat <- get_subject_matrix(subject_id)
  if (is.null(mat)) return(NULL)

  needed <- max(c(nodes_A, nodes_B))
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] sub-%s -> matrix is %s x %s; need >= %d for %s",
                    subject_id, nrow(mat), ncol(mat), needed, label))
    return(NULL)
  }
  mat[nodes_A, nodes_B, drop = FALSE]
}

fisher_z <- function(vals) {
  vals <- pmin(pmax(vals, -0.999999), 0.999999)
  atanh(vals)
}

mean_within_conn_z <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  vals <- m[upper.tri(m, diag = FALSE)]
  mean(fisher_z(vals), na.rm = TRUE)
}

mean_between_conn_z <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  vals <- as.vector(m)
  mean(fisher_z(vals), na.rm = TRUE)
}

##############################################
## Compute FC (Fisher-z mean) per SCHZ subject, per region
##############################################

subject_ids <- dat_clin$subject_id
fc_df <- data.frame(subject_id = subject_ids, stringsAsFactors = FALSE)

for (region_label in names(regions)) {
  rr <- regions[[region_label]]
  cat(sprintf("\n========== FC: %s ==========\n", toupper(region_label)))

  fc_vals <- sapply(subject_ids, function(subject_id) {
    if (rr$type == "within") {
      blk <- get_within_block(subject_id, nodes = rr$nodes, label = region_label)
      mean_within_conn_z(blk)
    } else {
      blk <- get_between_block(subject_id,
                               nodes_A = rr$nodes_A,
                               nodes_B = rr$nodes_B,
                               label = region_label)
      mean_between_conn_z(blk)
    }
  })
  fc_df[[region_label]] <- as.numeric(fc_vals)
}

dat_all <- merge(dat_clin, fc_df, by = "subject_id", all.x = TRUE)

##############################################
## Standardized beta + p-value extractor
##############################################

std_beta_p <- function(df, y, x, covars = NULL) {
  vars_needed <- c(y, x, covars)
  d <- df[complete.cases(df[, vars_needed, drop = FALSE]), vars_needed, drop = FALSE]
  if (nrow(d) < 8) return(c(n = nrow(d), beta = NA_real_, pval = NA_real_))

  for (nm in names(d)) {
    if (is.numeric(d[[nm]])) d[[nm]] <- as.numeric(scale(d[[nm]]))
  }

  fml <- if (is.null(covars) || !length(covars)) {
    as.formula(sprintf("%s ~ %s", y, x))
  } else {
    as.formula(sprintf("%s ~ %s + %s", y, x, paste(covars, collapse = " + ")))
  }

  fit <- tryCatch(lm(fml, data = d), error = function(e) NULL)
  if (is.null(fit)) return(c(n = nrow(d), beta = NA_real_, pval = NA_real_))

  sm <- summary(fit)$coefficients
  if (!(x %in% rownames(sm))) return(c(n = nrow(d), beta = NA_real_, pval = NA_real_))
  c(n = nrow(d), beta = unname(sm[x, "Estimate"]), pval = unname(sm[x, "Pr(>|t|)"]))
}

##############################################
## Run unadjusted and adjusted SCHZ models
##############################################

covars <- c("age", "gender", "ScannerSerialNumber")

out <- list(pipeline_iteration = pipeline_name)

for (region_label in names(regions)) {
  for (score_name in score_names) {
    r0 <- std_beta_p(dat_all, y = score_name, x = region_label, covars = NULL)
    prefix0 <- sprintf("schz_%s_%s_nocov", region_label, score_name)
    out[[sprintf("%s_n", prefix0)]] <- r0["n"]
    out[[sprintf("%s_beta", prefix0)]] <- r0["beta"]
    out[[sprintf("%s_pval", prefix0)]] <- r0["pval"]

    r1 <- std_beta_p(dat_all, y = score_name, x = region_label, covars = covars)
    prefix1 <- sprintf("schz_%s_%s_cov", region_label, score_name)
    out[[sprintf("%s_n", prefix1)]] <- r1["n"]
    out[[sprintf("%s_beta", prefix1)]] <- r1["beta"]
    out[[sprintf("%s_pval", prefix1)]] <- r1["pval"]
  }
}

final_df <- as.data.frame(out, stringsAsFactors = FALSE)

out_csv <- "within_network_correlation_scz_summary.csv"
write.csv(final_df, out_csv, row.names = FALSE)
cat("\nDone. Wrote:", out_csv, "\n")
