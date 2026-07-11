# scz_connectivity_within_icc_v2.R
# Description:
#   Computes direct 1-ICC = Var(Replicates) / Var(Total)
#   across repeated repetitions for one SCZ pipeline family.
#
# Input:
#   - participants.tsv
#   - atlas-Schaefer2018Combined_dseg.tsv
#   - repeated repetition directories under /mnt/datanas/mahan/snellius/scz/all_tsv, e.g.:
#       pipeline-Wang2023Simple_repetition-001
#       pipeline-Wang2023Simple_repetition-002
#
# Output:
#   - ICC/<pipeline_prefix>/<pipeline_prefix>_within_network_ICC_summary_scz.csv
#   - ICC/<pipeline_prefix>/<pipeline_prefix>_within_network_subject_variances_scz.csv
#
# Usage:
#   Rscript scz_connectivity_within_icc_v2.R pipeline-Wang2023Simple
#   Rscript scz_connectivity_within_icc_v2.R pipeline-Wang2023Simple /path/to/search/root
#   Rscript scz_connectivity_within_icc_v2.R pipeline-Wang2023Simple_repetition-002

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) {
  stop("Usage: Rscript scz_connectivity_within_icc_v2.R <pipeline_prefix_or_repetition_dir> [search_root]")
}

pipeline_arg <- sub("/+$", "", args[1])
pipeline_prefix <- basename(pipeline_arg)
pipeline_prefix <- sub("_repetition-[0-9]+$", "", pipeline_prefix)
search_root <- ifelse(length(args) >= 2, sub("/+$", "", args[2]), "/mnt/datanas/mahan/snellius/scz/all_tsv")

cat("Working directory:", getwd(), "\n")
cat("Pipeline prefix:", pipeline_prefix, "\n")
cat("Search root:", search_root, "\n")

## ---- Relative SCZ files ----
participants_fp <- "participants.tsv"
atlas_fp <- "atlas-Schaefer2018Combined_dseg.tsv"
if (!file.exists(atlas_fp) && file.exists("atlas-Schaefer2018Combined-dseg.tsv")) {
  atlas_fp <- "atlas-Schaefer2018Combined-dseg.tsv"
}

if (!file.exists(participants_fp)) stop("Cannot find ", participants_fp)
if (!file.exists(atlas_fp))        stop("Cannot find atlas file")
if (!dir.exists(search_root))      stop("Cannot find search_root ", search_root)

##############################################
## Find repetition directories for this pipeline
##############################################

all_dirs <- list.dirs(search_root, full.names = TRUE, recursive = FALSE)
dir_base <- basename(all_dirs)

patt <- paste0("^", pipeline_prefix, "_repetition-[0-9]+$")
hit_idx <- grep(patt, dir_base)

if (!length(hit_idx)) {
  stop("No repetition directories found matching pattern: ", patt)
}

iter_dirs <- all_dirs[hit_idx]
iter_base <- dir_base[hit_idx]

iter_num <- as.integer(sub("^.*_repetition-([0-9]+)$", "\\1", iter_base))
ord <- order(iter_num)
iter_dirs <- iter_dirs[ord]
iter_base <- iter_base[ord]
iter_num <- iter_num[ord]

cat("Found", length(iter_dirs), "repetition directories\n")
cat("First few:\n")
print(head(iter_base))

##############################################
## Load atlas and define SCZ regions
##############################################

atlas <- read.table(
  atlas_fp,
  header = FALSE,
  sep = "\t",
  stringsAsFactors = FALSE,
  col.names = c("id", "name")
)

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

## === SCZ-specific thalamus and cortical targets ===
thalamus_nodes <- atlas$id[which(grepl("Thalamus", names17, ignore.case = TRUE))]
sensory_nodes <- sort(unique(c(vis_nodes, som_nodes)))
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

ALL_subjects <- participants$subject_id
subject_group_df <- data.frame(
  id = participants$subject_id,
  group = as.character(participants$group),
  stringsAsFactors = FALSE
)

cat("N SCHZ participants:", sum(participants$group == "SCHZ"), "\n")
cat("N CONTROL participants:", sum(participants$group == "CONTROL"), "\n")
cat("N total participants:", length(ALL_subjects), "\n")

##############################################
## Matrix lookup helpers
##############################################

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

dir_tsv_cache <- new.env(parent = emptyenv())
matrix_cache <- new.env(parent = emptyenv())

get_tsv_files_for_dir <- function(one_iter_dir) {
  cache_key <- normalizePath(one_iter_dir, mustWork = FALSE)
  if (exists(cache_key, envir = dir_tsv_cache, inherits = FALSE)) {
    return(get(cache_key, envir = dir_tsv_cache, inherits = FALSE))
  }

  tsv_files <- list.files(one_iter_dir, pattern = "\\.tsv$", full.names = TRUE)
  out <- list(files = tsv_files, base = basename(tsv_files))
  assign(cache_key, out, envir = dir_tsv_cache)
  out
}

get_subject_matrix_from_dir <- function(subject_id, one_iter_dir) {
  cache_key <- paste(normalizePath(one_iter_dir, mustWork = FALSE), subject_id, sep = "||")
  if (exists(cache_key, envir = matrix_cache, inherits = FALSE)) {
    return(get(cache_key, envir = matrix_cache, inherits = FALSE)$mat)
  }

  tsv_info <- get_tsv_files_for_dir(one_iter_dir)
  tsv_files <- tsv_info$files
  if (!length(tsv_files)) {
    message(sprintf("[MISS DIR] No TSV files found in %s", one_iter_dir))
    assign(cache_key, list(mat = NULL), envir = matrix_cache)
    return(NULL)
  }

  tsv_base <- tsv_info$base
  patt <- sprintf("^sub-%s(_|$)", subject_id)
  hits <- grep(patt, tsv_base, ignore.case = TRUE)

  if (!length(hits)) {
    message(sprintf("[MISS] sub-%s -> no TSV found in %s", subject_id, basename(one_iter_dir)))
    assign(cache_key, list(mat = NULL), envir = matrix_cache)
    return(NULL)
  }

  if (length(hits) > 1) {
    message(sprintf("[MULTI] sub-%s -> %d TSVs match in %s; taking first: %s",
                    subject_id, length(hits), basename(one_iter_dir), tsv_base[hits[1]]))
  }

  mat <- read_matrix_from_file(tsv_files[hits[1]])
  assign(cache_key, list(mat = mat), envir = matrix_cache)
  mat
}

get_within_block <- function(subject_id, one_iter_dir, nodes, label = "NET") {
  mat <- get_subject_matrix_from_dir(subject_id, one_iter_dir)
  if (is.null(mat)) return(NULL)

  needed <- max(nodes)
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] sub-%s in %s -> matrix is %s x %s; need >= %d for %s",
                    subject_id, basename(one_iter_dir), nrow(mat), ncol(mat), needed, label))
    return(NULL)
  }

  mat[nodes, nodes, drop = FALSE]
}

get_between_block <- function(subject_id, one_iter_dir, nodes_A, nodes_B, label = "A-B") {
  mat <- get_subject_matrix_from_dir(subject_id, one_iter_dir)
  if (is.null(mat)) return(NULL)

  needed <- max(c(nodes_A, nodes_B))
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] sub-%s in %s -> matrix is %s x %s; need >= %d for %s",
                    subject_id, basename(one_iter_dir), nrow(mat), ncol(mat), needed, label))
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

##############################################
## Build long repeated-measures dataset
##############################################

extract_subject_id_from_tsv <- function(fp) {
  base <- basename(fp)
  sub("^sub-([^_]+).*$", "\\1", base)
}

compute_region_values_from_matrix <- function(mat, rr, region_label, subject_id, iter_name) {
  if (is.null(mat)) {
    return(c(value_raw = NA_real_, value_z = NA_real_))
  }

  if (rr$type == "within") {
    needed <- max(rr$nodes)
    if (needed > nrow(mat) || needed > ncol(mat)) {
      message(sprintf("[DIM] sub-%s in %s -> matrix is %s x %s; need >= %d for %s",
                      subject_id, iter_name, nrow(mat), ncol(mat), needed, region_label))
      return(c(value_raw = NA_real_, value_z = NA_real_))
    }
    block_mat <- mat[rr$nodes, rr$nodes, drop = FALSE]
    return(c(
      value_raw = mean_within_conn(block_mat),
      value_z = mean_within_conn_z(block_mat)
    ))
  }

  needed <- max(c(rr$nodes_A, rr$nodes_B))
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] sub-%s in %s -> matrix is %s x %s; need >= %d for %s",
                    subject_id, iter_name, nrow(mat), ncol(mat), needed, region_label))
    return(c(value_raw = NA_real_, value_z = NA_real_))
  }
  block_mat <- mat[rr$nodes_A, rr$nodes_B, drop = FALSE]
  c(
    value_raw = mean_between_conn(block_mat),
    value_z = mean_between_conn_z(block_mat)
  )
}

collect_all_region_values <- function(iter_dirs, regions, group_df) {
  valid_subjects <- group_df$id
  group_map <- setNames(group_df$group, group_df$id)
  out_list <- list()
  k <- 1
  n_files_seen <- 0
  n_files_used <- 0
  n_files_skipped <- 0

  for (j in seq_along(iter_dirs)) {
    one_iter_dir <- iter_dirs[j]
    iter_name <- basename(one_iter_dir)
    iter_no <- as.integer(sub("^.*_repetition-([0-9]+)$", "\\1", iter_name))
    tsv_info <- get_tsv_files_for_dir(one_iter_dir)

    if (!length(tsv_info$files)) {
      message(sprintf("[MISS DIR] No TSV files found in %s", one_iter_dir))
      next
    }

    for (fp in tsv_info$files) {
      n_files_seen <- n_files_seen + 1
      subject_id <- extract_subject_id_from_tsv(fp)

      if (!(subject_id %in% valid_subjects)) {
        n_files_skipped <- n_files_skipped + 1
        next
      }

      mat <- read_matrix_from_file(fp)
      if (is.null(mat)) next

      n_files_used <- n_files_used + 1
      grp <- group_map[[subject_id]]

      for (region_label in names(regions)) {
        vals <- compute_region_values_from_matrix(
          mat = mat,
          rr = regions[[region_label]],
          region_label = region_label,
          subject_id = subject_id,
          iter_name = iter_name
        )

        out_list[[k]] <- data.frame(
          pipeline_prefix = pipeline_prefix,
          repetition_dir = iter_name,
          repetition = iter_no,
          network = region_label,
          id = subject_id,
          group = grp,
          value_raw = unname(vals["value_raw"]),
          value_z = unname(vals["value_z"]),
          stringsAsFactors = FALSE
        )
        k <- k + 1
      }
    }
  }

  cat("TSV files seen:", n_files_seen, "\n")
  cat("TSV files used:", n_files_used, "\n")
  cat("TSV files skipped because subject is not in participants.tsv:", n_files_skipped, "\n")

  if (!length(out_list)) {
    return(data.frame())
  }

  out <- do.call(rbind, out_list)
  available_subjects <- unique(out[, c("id", "group")])
  cat("Available QC-passed subjects used:", nrow(available_subjects), "\n")
  cat("Available SCHZ subjects used:", sum(available_subjects$group == "SCHZ"), "\n")
  cat("Available CONTROL subjects used:", sum(available_subjects$group == "CONTROL"), "\n")
  out
}

collect_region_values <- function(region_label, subjects, group_df, iter_dirs, rr) {
  out_list <- vector("list", length(subjects) * length(iter_dirs))
  k <- 1

  for (subject_id in subjects) {
    grp <- group_df$group[match(subject_id, group_df$id)]

    for (j in seq_along(iter_dirs)) {
      one_iter_dir <- iter_dirs[j]
      iter_name <- basename(one_iter_dir)
      iter_no <- as.integer(sub("^.*_repetition-([0-9]+)$", "\\1", iter_name))

      block_mat <- if (rr$type == "within") {
        get_within_block(subject_id, one_iter_dir, nodes = rr$nodes, label = region_label)
      } else {
        get_between_block(subject_id, one_iter_dir,
                          nodes_A = rr$nodes_A, nodes_B = rr$nodes_B,
                          label = region_label)
      }

      raw_val <- if (rr$type == "within") mean_within_conn(block_mat) else mean_between_conn(block_mat)
      z_val <- if (rr$type == "within") mean_within_conn_z(block_mat) else mean_between_conn_z(block_mat)

      out_list[[k]] <- data.frame(
        pipeline_prefix = pipeline_prefix,
        repetition_dir = iter_name,
        repetition = iter_no,
        network = region_label,
        id = subject_id,
        group = grp,
        value_raw = raw_val,
        value_z = z_val,
        stringsAsFactors = FALSE
      )
      k <- k + 1
    }
  }

  do.call(rbind, out_list)
}

##############################################
## Direct 1-ICC computation
##   Var(Replicates) = average per-subject variance
##   Var(Total)      = variance of pooled subject x replicate values
##############################################

calc_one_minus_icc <- function(df_long, value_col) {
  vals <- df_long[[value_col]]
  df_use <- df_long[!is.na(vals), c("id", "group", value_col)]
  names(df_use)[3] <- "value"

  if (nrow(df_use) < 2) return(NULL)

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
      sd_reps = if (sum(!is.na(x)) >= 2) sd(x, na.rm = TRUE) else NA_real_,
      stringsAsFactors = FALSE
    )
  })

  subj_stats <- do.call(rbind, subj_stats)

  valid_subj_var <- subj_stats$var_reps[!is.na(subj_stats$var_reps)]
  if (length(valid_subj_var) < 2) return(NULL)

  var_replicates <- mean(valid_subj_var, na.rm = TRUE)
  var_total <- var(df_use$value, na.rm = TRUE)

  one_minus_icc <- var_replicates / var_total
  icc <- 1 - one_minus_icc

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

  schz_comp <- get_group_component("SCHZ")
  control_comp <- get_group_component("CONTROL")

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

    var_replicates_SCHZ = schz_comp["var_rep"],
    var_total_SCHZ = schz_comp["var_total"],
    one_minus_icc_SCHZ = schz_comp["one_minus_icc"],
    icc_SCHZ = schz_comp["icc"],

    var_replicates_CONTROL = control_comp["var_rep"],
    var_total_CONTROL = control_comp["var_total"],
    one_minus_icc_CONTROL = control_comp["one_minus_icc"],
    icc_CONTROL = control_comp["icc"],

    stringsAsFactors = FALSE
  )

  subj_stats$pipeline_prefix <- unique(df_long$pipeline_prefix)
  subj_stats$network <- unique(df_long$network)
  subj_stats$metric <- value_col

  list(summary = summary_row, subject_stats = subj_stats)
}

##############################################
## Run all regions
##############################################

summary_rows <- list()
subject_rows <- list()

df_all_long <- collect_all_region_values(
  iter_dirs = iter_dirs,
  regions = regions,
  group_df = subject_group_df
)

if (nrow(df_all_long) == 0) {
  stop("No connectivity values were collected from available TSV files.")
}

cat("Collected connectivity rows:", nrow(df_all_long), "\n")
cat("Subjects with at least one TSV:", length(unique(df_all_long$id)), "\n")

run_one_region <- function(region_label) {
  cat("\n==========", toupper(region_label), "==========\n")

  df_long <- df_all_long[df_all_long$network == region_label, , drop = FALSE]

  res_raw <- calc_one_minus_icc(df_long, "value_raw")
  res_z <- calc_one_minus_icc(df_long, "value_z")

  if (!is.null(res_raw)) {
    summary_rows[[paste0(region_label, "_raw")]] <<- res_raw$summary
    subject_rows[[paste0(region_label, "_raw")]] <<- res_raw$subject_stats
  } else {
    message("[SKIP] ", region_label, " raw -> insufficient data")
  }

  if (!is.null(res_z)) {
    summary_rows[[paste0(region_label, "_z")]] <<- res_z$summary
    subject_rows[[paste0(region_label, "_z")]] <<- res_z$subject_stats
  } else {
    message("[SKIP] ", region_label, " z -> insufficient data")
  }
}

for (region_label in names(regions)) {
  run_one_region(region_label)
}

##############################################
## Write outputs
##############################################

icc_root_dir <- "ICC"
pipeline_out_dir <- file.path(icc_root_dir, pipeline_prefix)

if (!dir.exists(icc_root_dir)) {
  dir.create(icc_root_dir)
}
if (!dir.exists(pipeline_out_dir)) {
  dir.create(pipeline_out_dir)
}

final_summary <- do.call(rbind, summary_rows[!sapply(summary_rows, is.null)])
final_subject <- do.call(rbind, subject_rows[!sapply(subject_rows, is.null)])

if (is.null(final_summary) || nrow(final_summary) == 0) {
  stop("No ICC results were produced.")
}

summary_out <- file.path(
  pipeline_out_dir,
  paste0(pipeline_prefix, "_within_network_ICC_summary_scz.csv")
)

subject_out <- file.path(
  pipeline_out_dir,
  paste0(pipeline_prefix, "_within_network_subject_variances_scz.csv")
)

write.csv(final_summary, summary_out, row.names = FALSE)
cat("\nDone. Wrote: ", summary_out, "\n", sep = "")

if (!is.null(final_subject) && nrow(final_subject) > 0) {
  write.csv(final_subject, subject_out, row.names = FALSE)
  cat("Done. Wrote: ", subject_out, "\n", sep = "")
}
