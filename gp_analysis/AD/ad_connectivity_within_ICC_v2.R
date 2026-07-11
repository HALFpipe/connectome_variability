# ad_connectivity_within_ICC_v2.R
# Description:
#   Computes direct 1-ICC = Var(Replicates) / Var(Total)
#   across repeated repetitions for one pipeline family.
#
# Input:
#   - oasis_subjects.csv
#   - atlas-Schaefer2018Combined_dseg.tsv
#   - repeated repetition directories, e.g.:
#       pipeline-noConfounds_repetition-001
#       pipeline-noConfounds_repetition-002
#       ...
#       pipeline-noConfounds_repetition-100
#
# Output:
#   - within_network_ICC_summary.csv
#   - within_network_subject_variances.csv
#
# Usage:
#   Rscript ad_connectivity_within_ICC_v2.R pipeline-noConfounds
#
# Optional:
#   Rscript ad_connectivity_within_ICC_v2.R pipeline-noConfounds /path/to/search/root

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript ad_connectivity_within_ICC_v2.R <pipeline_prefix> [search_root]")
}

pipeline_prefix <- args[1]                  # e.g. "pipeline-noConfounds"
search_root     <- ifelse(length(args) >= 2, args[2], ".")

cat("Working directory:", getwd(), "\n")
cat("Pipeline prefix:", pipeline_prefix, "\n")
cat("Search root:", search_root, "\n")

## ---- Relative file paths ----
subjects_fp <- "oasis_subjects.csv"
atlas_fp    <- "atlas-Schaefer2018Combined_dseg.tsv"

if (!file.exists(subjects_fp)) stop("Cannot find ", subjects_fp)
if (!file.exists(atlas_fp)) stop("Cannot find ", atlas_fp)
if (!dir.exists(search_root)) stop("Cannot find search_root ", search_root)

## =========================================================
## Find repetition directories for this pipeline
## =========================================================
all_dirs <- list.dirs(search_root, full.names = TRUE, recursive = FALSE)
dir_base <- basename(all_dirs)

patt <- paste0("^", pipeline_prefix, "_repetition-[0-9]+$")
hit_idx <- grep(patt, dir_base)

if (!length(hit_idx)) {
  stop("No repetition directories found matching pattern: ", patt)
}

iter_dirs <- all_dirs[hit_idx]
iter_base <- dir_base[hit_idx]

## Sort numerically by repetition number
iter_num <- as.integer(sub("^.*_repetition-([0-9]+)$", "\\1", iter_base))
ord <- order(iter_num)
iter_dirs <- iter_dirs[ord]
iter_base <- iter_base[ord]
iter_num  <- iter_num[ord]

cat("Found", length(iter_dirs), "repetition directories\n")
cat("First few:\n")
print(head(iter_base))

## =========================================================
## Load atlas
## =========================================================
atlas <- read.table(
  atlas_fp,
  header = FALSE,
  sep = "\t",
  stringsAsFactors = FALSE,
  col.names = c("id", "name")
)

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

## =========================================================
## Subject lists
## =========================================================
subjects <- read.csv(subjects_fp, stringsAsFactors = FALSE)
required_subject_cols <- c("diagnosis", "MR.ID")
missing_subject_cols <- setdiff(required_subject_cols, names(subjects))
if (length(missing_subject_cols)) {
  stop("Missing columns in ", subjects_fp, ": ", paste(missing_subject_cols, collapse = ", "))
}

subjects$diagnosis <- tolower(subjects$diagnosis)
AD_subjects <- subjects$MR.ID[subjects$diagnosis == "ad"]
CN_subjects <- subjects$MR.ID[subjects$diagnosis == "cn"]
ALL_subjects <- c(AD_subjects, CN_subjects)

cat("N AD subjects:", length(AD_subjects), "\n")
cat("N CN subjects:", length(CN_subjects), "\n")
cat("N total subjects:", length(ALL_subjects), "\n")

subject_group_df <- rbind(
  data.frame(id = AD_subjects, group = "AD", stringsAsFactors = FALSE),
  data.frame(id = CN_subjects, group = "CN", stringsAsFactors = FALSE)
)

## =========================================================
## Helper to parse MR.ID and extract subject + session
## =========================================================
parse_mrid <- function(mrid) {
  list(
    subj = sub("_MR_.*$", "", mrid),
    ses  = sub("^.*_MR_(d[0-9]+)$", "\\1", mrid)
  )
}

## =========================================================
## Read one TSV into a numeric matrix
## =========================================================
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

## =========================================================
## Get subject matrix from one repetition directory
## Match only subject ID, same as your original script
## =========================================================
get_subject_matrix_from_dir <- function(mrid, one_iter_dir) {
  tsv_files <- list.files(one_iter_dir, pattern = "\\.tsv$", full.names = TRUE)
  if (!length(tsv_files)) {
    message(sprintf("[MISS DIR] No TSV files found in %s", one_iter_dir))
    return(NULL)
  }

  tsv_base <- basename(tsv_files)
  ids <- parse_mrid(mrid)
  patt <- sprintf("sub-%s.*\\.tsv$", ids$subj)
  hits <- grep(patt, tsv_base, ignore.case = TRUE)

  if (!length(hits)) {
    message(sprintf("[MISS] %s -> no TSV found in %s for subject sub-%s",
                    mrid, basename(one_iter_dir), ids$subj))
    return(NULL)
  }

  if (length(hits) > 1) {
    message(sprintf("[MULTI] %s -> %d TSVs match in %s; taking first: %s",
                    mrid, length(hits), basename(one_iter_dir), tsv_base[hits[1]]))
  }

  fp <- tsv_files[hits[1]]
  read_matrix_from_file(fp)
}

## =========================================================
## Block extraction helpers
## =========================================================
get_within_block <- function(mrid, one_iter_dir, nodes, label = "NET") {
  mat <- get_subject_matrix_from_dir(mrid, one_iter_dir)
  if (is.null(mat)) return(NULL)

  needed <- max(nodes)
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] %s in %s -> matrix is %s x %s; need >= %d for %s",
                    mrid, basename(one_iter_dir),
                    as.character(nrow(mat)), as.character(ncol(mat)),
                    needed, label))
    return(NULL)
  }

  mat[nodes, nodes, drop = FALSE]
}

get_between_block <- function(mrid, one_iter_dir, nodes_A, nodes_B, label = "A-B") {
  mat <- get_subject_matrix_from_dir(mrid, one_iter_dir)
  if (is.null(mat)) return(NULL)

  needed <- max(c(nodes_A, nodes_B))
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] %s in %s -> matrix is %s x %s; need >= %d for %s",
                    mrid, basename(one_iter_dir),
                    as.character(nrow(mat)), as.character(ncol(mat)),
                    needed, label))
    return(NULL)
  }

  mat[nodes_A, nodes_B, drop = FALSE]
}

## =========================================================
## Mean connectivity helpers
## =========================================================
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
  vals <- pmin(pmax(vals, -0.999999), 0.999999)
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
  vals <- pmin(pmax(vals, -0.999999), 0.999999)
  mean(atanh(vals), na.rm = TRUE)
}

## =========================================================
## Build long repeated-measures dataset for one network
## =========================================================
collect_network_values <- function(network_label, subjects, group_df, iter_dirs,
                                   block_type = c("within", "between"),
                                   nodes_A, nodes_B = NULL,
                                   mean_fun_raw, mean_fun_z) {
  block_type <- match.arg(block_type)

  out_list <- vector("list", length(subjects) * length(iter_dirs))
  k <- 1

  for (mrid in subjects) {
    grp <- group_df$group[match(mrid, group_df$id)]

    for (j in seq_along(iter_dirs)) {
      one_iter_dir <- iter_dirs[j]
      iter_name <- basename(one_iter_dir)
      iter_no   <- as.integer(sub("^.*_repetition-([0-9]+)$", "\\1", iter_name))

      block_mat <- if (block_type == "within") {
        get_within_block(mrid, one_iter_dir, nodes = nodes_A, label = network_label)
      } else {
        get_between_block(mrid, one_iter_dir, nodes_A = nodes_A, nodes_B = nodes_B, label = network_label)
      }

      raw_val <- mean_fun_raw(block_mat)
      z_val   <- mean_fun_z(block_mat)

      out_list[[k]] <- data.frame(
        pipeline_prefix = pipeline_prefix,
        repetition_dir   = iter_name,
        repetition       = iter_no,
        network         = network_label,
        id              = mrid,
        group           = grp,
        value_raw       = raw_val,
        value_z         = z_val,
        stringsAsFactors = FALSE
      )
      k <- k + 1
    }
  }

  do.call(rbind, out_list)
}

## =========================================================
## Direct 1-ICC computation
##   Var(Replicates) = average per-subject variance
##   Var(Total)      = variance of pooled subject x replicate values
## =========================================================
calc_one_minus_icc <- function(df_long, value_col) {
  vals <- df_long[[value_col]]
  df_use <- df_long[!is.na(vals), c("id", "group", value_col)]
  names(df_use)[3] <- "value"

  if (nrow(df_use) < 2) {
    return(NULL)
  }

  ## Per-subject replicate variance
  split_vals <- split(df_use$value, df_use$id)

  subj_stats <- lapply(names(split_vals), function(sid) {
    x <- split_vals[[sid]]
    grp <- unique(df_use$group[df_use$id == sid])[1]

    data.frame(
      id = sid,
      group = grp,
      n_reps = sum(!is.na(x)),
      mean_value = mean(x, na.rm = TRUE),
      var_reps = if (sum(!is.na(x)) >= 2) var(x, na.rm = TRUE) else NA_real_,
      sd_reps  = if (sum(!is.na(x)) >= 2) sd(x, na.rm = TRUE) else NA_real_,
      stringsAsFactors = FALSE
    )
  })

  subj_stats <- do.call(rbind, subj_stats)

  ## Need at least 2 subjects with replicate variance
  valid_subj_var <- subj_stats$var_reps[!is.na(subj_stats$var_reps)]
  if (length(valid_subj_var) < 2) {
    return(NULL)
  }

  var_replicates <- mean(valid_subj_var, na.rm = TRUE)
  var_total <- var(df_use$value, na.rm = TRUE)

  one_minus_icc <- var_replicates / var_total
  icc <- 1 - one_minus_icc

  ## Optional group-specific versions
  get_group_component <- function(gname) {
    sub_ids <- subj_stats$id[subj_stats$group == gname & !is.na(subj_stats$var_reps)]
    sub_vals <- df_use$value[df_use$group == gname]

    if (length(sub_ids) < 2 || length(na.omit(sub_vals)) < 2) {
      return(c(var_rep = NA_real_, var_total = NA_real_, one_minus_icc = NA_real_, icc = NA_real_))
    }

    vr <- mean(subj_stats$var_reps[subj_stats$group == gname], na.rm = TRUE)
    vt <- var(sub_vals, na.rm = TRUE)
    omi <- vr / vt
    icc_g <- 1 - omi
    c(var_rep = vr, var_total = vt, one_minus_icc = omi, icc = icc_g)
  }

  ad_comp <- get_group_component("AD")
  cn_comp <- get_group_component("CN")

  summary_row <- data.frame(
    pipeline_prefix = unique(df_long$pipeline_prefix),
    network = unique(df_long$network),
    metric = value_col,
    n_subjects_total = nrow(subj_stats),
    n_subjects_with_var = sum(!is.na(subj_stats$var_reps)),
    n_observations = nrow(df_use),
    mean_n_reps_per_subject = mean(subj_stats$n_reps, na.rm = TRUE),

    var_replicates = var_replicates,
    var_total = var_total,
    one_minus_icc = one_minus_icc,
    icc = icc,

    var_replicates_AD = ad_comp["var_rep"],
    var_total_AD = ad_comp["var_total"],
    one_minus_icc_AD = ad_comp["one_minus_icc"],
    icc_AD = ad_comp["icc"],

    var_replicates_CN = cn_comp["var_rep"],
    var_total_CN = cn_comp["var_total"],
    one_minus_icc_CN = cn_comp["one_minus_icc"],
    icc_CN = cn_comp["icc"],

    stringsAsFactors = FALSE
  )

  subj_stats$pipeline_prefix <- unique(df_long$pipeline_prefix)
  subj_stats$network <- unique(df_long$network)
  subj_stats$metric <- value_col

  list(summary = summary_row, subject_stats = subj_stats)
}

## =========================================================
## Run all networks
## =========================================================
summary_rows <- list()
subject_rows <- list()

run_one_network <- function(network_label, block_type, nodes_A, nodes_B = NULL,
                            mean_fun_raw, mean_fun_z) {
  cat("\n==========", toupper(network_label), "==========\n")

  df_long <- collect_network_values(
    network_label = network_label,
    subjects = ALL_subjects,
    group_df = subject_group_df,
    iter_dirs = iter_dirs,
    block_type = block_type,
    nodes_A = nodes_A,
    nodes_B = nodes_B,
    mean_fun_raw = mean_fun_raw,
    mean_fun_z = mean_fun_z
  )

  res_raw <- calc_one_minus_icc(df_long, "value_raw")
  res_z   <- calc_one_minus_icc(df_long, "value_z")

  if (!is.null(res_raw)) {
    summary_rows[[paste0(network_label, "_raw")]] <<- res_raw$summary
    subject_rows[[paste0(network_label, "_raw")]] <<- res_raw$subject_stats
  } else {
    message("[SKIP] ", network_label, " raw -> insufficient data")
  }

  if (!is.null(res_z)) {
    summary_rows[[paste0(network_label, "_z")]] <<- res_z$summary
    subject_rows[[paste0(network_label, "_z")]] <<- res_z$subject_stats
  } else {
    message("[SKIP] ", network_label, " z -> insufficient data")
  }
}

## --- Within-network ---
run_one_network("dmn", "within", dmn_nodes, NULL, mean_within_conn, mean_within_conn_z)
run_one_network("dan", "within", dan_nodes, NULL, mean_within_conn, mean_within_conn_z)
run_one_network("fpn", "within", fpn_nodes, NULL, mean_within_conn, mean_within_conn_z)
run_one_network("lim", "within", lim_nodes, NULL, mean_within_conn, mean_within_conn_z)
run_one_network("van", "within", van_nodes, NULL, mean_within_conn, mean_within_conn_z)
run_one_network("vis", "within", vis_nodes, NULL, mean_within_conn, mean_within_conn_z)
run_one_network("som", "within", som_nodes, NULL, mean_within_conn, mean_within_conn_z)
run_one_network("tmp", "within", tmp_nodes, NULL, mean_within_conn, mean_within_conn_z)

## --- Between-block ---
run_one_network("dmn_antpost", "between", dmn_ant, dmn_post, mean_between_conn, mean_between_conn_z)
run_one_network("dmn_mpfc_pcc", "between", dmn_mpfc, dmn_pcc, mean_between_conn, mean_between_conn_z)

## =========================================================
## Create output directory structure
## =========================================================
icc_root_dir <- "ICC"
pipeline_out_dir <- file.path(icc_root_dir, pipeline_prefix)

if (!dir.exists(icc_root_dir)) {
  dir.create(icc_root_dir)
}
if (!dir.exists(pipeline_out_dir)) {
  dir.create(pipeline_out_dir)
}

## =========================================================
## Write outputs
## =========================================================
final_summary <- do.call(rbind, summary_rows[!sapply(summary_rows, is.null)])
final_subject <- do.call(rbind, subject_rows[!sapply(subject_rows, is.null)])

if (is.null(final_summary) || nrow(final_summary) == 0) {
  stop("No ICC results were produced.")
}

summary_out <- file.path(
  pipeline_out_dir,
  paste0(pipeline_prefix, "_within_network_ICC_summary.csv")
)

subject_out <- file.path(
  pipeline_out_dir,
  paste0(pipeline_prefix, "_within_network_subject_variances.csv")
)

write.csv(final_summary, summary_out, row.names = FALSE)
cat("\nDone. Wrote: ", summary_out, "\n", sep = "")

if (!is.null(final_subject) && nrow(final_subject) > 0) {
  write.csv(final_subject, subject_out, row.names = FALSE)
  cat("Done. Wrote: ", subject_out, "\n", sep = "")
}
