##############################################
## Usage:
##   Rscript scz_connectivity_within_bayes_v2.R pipeline-Wang2023Simple_repetition-002
##   Rscript scz_connectivity_within_bayes_v2.R /mnt/datanas/mahan/snellius/scz/all_tsv/pipeline-Wang2023Simple_repetition-002
##############################################

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript scz_connectivity_within_bayes_v2.R <pipeline_directory_or_name>")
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
atlas_fp <- "atlas-Schaefer2018Combined_dseg.tsv"
if (!file.exists(atlas_fp) && file.exists("atlas-Schaefer2018Combined-dseg.tsv")) {
  atlas_fp <- "atlas-Schaefer2018Combined-dseg.tsv"
}

if (!file.exists(participants_fp)) stop("Cannot find ", participants_fp)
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

## === SCZ-specific thalamus and cortical targets, kept from connectivity_within_v1.R ===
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
## Participants and groups
##############################################

participants <- read.delim(participants_fp, stringsAsFactors = FALSE, check.names = FALSE)

required_cols <- c("participant_id", "diagnosis")
missing_cols <- setdiff(required_cols, names(participants))
if (length(missing_cols)) {
  stop("participants.tsv is missing required column(s): ", paste(missing_cols, collapse = ", "))
}

participants <- participants[participants$diagnosis %in% c("SCHZ", "CONTROL"), ]
participants$subject_id <- sub("^sub-", "", participants$participant_id)
participants$group <- factor(participants$diagnosis, levels = c("CONTROL", "SCHZ"))

participants <- participants[
  !is.na(participants$subject_id) &
    !is.na(participants$group),
]

cat("N SCHZ participants:", sum(participants$group == "SCHZ"), "\n")
cat("N CONTROL participants:", sum(participants$group == "CONTROL"), "\n")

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
## Block extraction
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

##############################################
## Mean connectivity helpers
##############################################

fisher_z <- function(vals) {
  vals <- pmin(pmax(vals, -0.999999), 0.999999)
  atanh(vals)
}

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
  mean(fisher_z(vals), na.rm = TRUE)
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
  mean(fisher_z(vals), na.rm = TRUE)
}

cohens_d <- function(x, y) {
  nx <- length(x)
  ny <- length(y)
  if (nx < 2 || ny < 2) return(NA_real_)
  sx <- sd(x)
  sy <- sd(y)
  sd_pooled <- sqrt(((nx - 1) * sx^2 + (ny - 1) * sy^2) / (nx + ny - 2))
  if (!is.finite(sd_pooled) || sd_pooled == 0) return(NA_real_)
  (mean(x) - mean(y)) / sd_pooled
}

##############################################
## Bayes Factor helper (two-sample BF10)
##############################################

bf10_ttest <- function(vals_schz, vals_control, rscale = 0.707) {
  if (!requireNamespace("BayesFactor", quietly = TRUE)) {
    stop("Package 'BayesFactor' is required. Install it with: install.packages('BayesFactor')")
  }

  x <- vals_schz[is.finite(vals_schz)]
  y <- vals_control[is.finite(vals_control)]
  if (length(x) < 2 || length(y) < 2) return(NA_real_)

  bf_obj <- BayesFactor::ttestBF(x = x, y = y, paired = FALSE, rscale = rscale)
  bf_ex <- BayesFactor::extractBF(bf_obj, onlybf = TRUE)

  bf10 <- suppressWarnings(as.numeric(bf_ex[1]))
  if (!is.finite(bf10)) return(NA_real_)
  bf10
}

##############################################
## One-run analysis wrapper: returns ONE summary row
##############################################

run_analysis <- function(network_label, values_raw, values_z) {
  df <- merge(
    participants,
    data.frame(subject_id = names(values_raw),
               val_raw = as.numeric(values_raw),
               val_z = as.numeric(values_z),
               stringsAsFactors = FALSE),
    by = "subject_id",
    all = FALSE
  )
  df$group <- factor(df$group, levels = c("CONTROL", "SCHZ"))

  ## --- RAW ---
  df_raw <- subset(df, !is.na(val_raw))
  if (nrow(df_raw) < 4 || length(unique(df_raw$group)) < 2) {
    message(sprintf("[SKIP] %s -> insufficient RAW data after NA removal", network_label))
    return(NULL)
  }

  schz_vals_raw <- df_raw$val_raw[df_raw$group == "SCHZ"]
  control_vals_raw <- df_raw$val_raw[df_raw$group == "CONTROL"]

  n_schz_raw <- length(schz_vals_raw)
  n_control_raw <- length(control_vals_raw)
  mean_schz_raw <- mean(schz_vals_raw)
  mean_control_raw <- mean(control_vals_raw)
  sd_schz_raw <- sd(schz_vals_raw)
  sd_control_raw <- sd(control_vals_raw)
  bf10_raw <- bf10_ttest(schz_vals_raw, control_vals_raw)

  ## --- Z ---
  df_z <- subset(df, !is.na(val_z))
  if (nrow(df_z) < 4 || length(unique(df_z$group)) < 2) {
    message(sprintf("[SKIP] %s -> insufficient Z data after NA removal", network_label))
    return(NULL)
  }

  schz_vals_z <- df_z$val_z[df_z$group == "SCHZ"]
  control_vals_z <- df_z$val_z[df_z$group == "CONTROL"]

  n_schz_z <- length(schz_vals_z)
  n_control_z <- length(control_vals_z)
  mean_schz_z <- mean(schz_vals_z)
  mean_control_z <- mean(control_vals_z)
  sd_schz_z <- sd(schz_vals_z)
  sd_control_z <- sd(control_vals_z)
  bf10_z <- bf10_ttest(schz_vals_z, control_vals_z)

  data.frame(
    pipeline_iteration = pipeline_name,
    network = network_label,

    n_SCHZ_raw = n_schz_raw,
    mean_SCHZ_raw = mean_schz_raw,
    sd_SCHZ_raw = sd_schz_raw,
    n_CONTROL_raw = n_control_raw,
    mean_CONTROL_raw = mean_control_raw,
    sd_CONTROL_raw = sd_control_raw,
    BF10_raw = bf10_raw,
    cohens_d_raw = cohens_d(schz_vals_raw, control_vals_raw),

    n_SCHZ_z = n_schz_z,
    mean_SCHZ_z = mean_schz_z,
    sd_SCHZ_z = sd_schz_z,
    mean_SCHZ_z_r = tanh(mean_schz_z),
    n_CONTROL_z = n_control_z,
    mean_CONTROL_z = mean_control_z,
    sd_CONTROL_z = sd_control_z,
    mean_CONTROL_z_r = tanh(mean_control_z),
    BF10_z = bf10_z,
    cohens_d_z = cohens_d(schz_vals_z, control_vals_z),
    stringsAsFactors = FALSE
  )
}

##############################################
## Run all analyses and write ONE output CSV
##############################################

out_csv <- "within_network_output_summary_scz_bayes.csv"
all_rows <- list()

subject_ids <- participants$subject_id

for (network_label in names(regions)) {
  rr <- regions[[network_label]]
  cat(sprintf("\n========== %s ==========\n", toupper(network_label)))

  if (rr$type == "within") {
    blocks <- setNames(
      lapply(subject_ids, get_within_block, nodes = rr$nodes, label = network_label),
      subject_ids
    )
    values_raw <- sapply(blocks, mean_within_conn)
    values_z <- sapply(blocks, mean_within_conn_z)
  } else {
    blocks <- setNames(
      lapply(subject_ids, get_between_block,
             nodes_A = rr$nodes_A, nodes_B = rr$nodes_B, label = network_label),
      subject_ids
    )
    values_raw <- sapply(blocks, mean_between_conn)
    values_z <- sapply(blocks, mean_between_conn_z)
  }

  all_rows[[network_label]] <- run_analysis(network_label, values_raw, values_z)
}

final_df <- do.call(rbind, all_rows[!sapply(all_rows, is.null)])

if (is.null(final_df) || nrow(final_df) == 0) {
  stop("No within-network results were produced (all analyses skipped or missing).")
}

write.csv(final_df, out_csv, row.names = FALSE)
cat("\nDone. Wrote:", out_csv, "\n")
