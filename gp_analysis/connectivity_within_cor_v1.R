# connectivity_between_ver.R
# Description: Between-network connectivity analysis
# Input:
#   - ad_final.csv #with clinical scores
#   - cn_final.csv #with clinical scores
#   - atlas-Schaefer2018Combined_dseg.tsv
#   - pipeline directory with TSV matrices
# Output:
#   - within_network_correlation_summary.csv
## Usage:
##   Rscript connectivity_within_cor_version.R pipeline-noConfounds_iteration-001
##############################################

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1) stop("Usage: Rscript connectivity_within_cor_4sets.R <pipeline_directory>")

pipeline_dir <- args[1]
pipeline_dir <- sub("/+$", "", pipeline_dir)
pipeline_name <- basename(pipeline_dir)

cat("Working directory:", getwd(), "\n")
cat("Using pipeline directory:", pipeline_dir, "\n")

## ---- Relative file paths ----
ad_fp    <- "ad_final.csv"
cn_fp    <- "cn_final.csv"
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

## === DMN (anterior / posterior) node indices ===
dmn_ant_idx <- which(grepl("Default", names17, ignore.case = TRUE) & grepl("PFCm|PFCd|PFCl|PFCv", names17))
dmn_ant <- atlas$id[dmn_ant_idx]

dmn_post_idx <- which(grepl("Default", names17, ignore.case = TRUE) & grepl("pCunPCC|Rsp|PHC", names17))
dmn_post <- atlas$id[dmn_post_idx]

## === DMN (mPFC / PCC) node indices ===
dmn_mpfc_idx <- which(grepl("Default", names17, ignore.case = TRUE) & grepl("PFCm", names17))
dmn_mpfc <- atlas$id[dmn_mpfc_idx]

dmn_pcc_idx <- which(grepl("Default", names17, ignore.case = TRUE) & grepl("pCunPCC", names17))
dmn_pcc <- atlas$id[dmn_pcc_idx]

## === Read clinical files ===
ad_clin <- read.csv(ad_fp, stringsAsFactors = FALSE)
cn_clin <- read.csv(cn_fp, stringsAsFactors = FALSE)

needed_cols <- c("MR.ID","DeviceSerialNumber","age","sex","educ","MMSE","CDRSUM","CDRTOT","FAQ_total","NPI_total_severity")
miss_ad <- setdiff(needed_cols, names(ad_clin))
miss_cn <- setdiff(needed_cols, names(cn_clin))
if (length(miss_ad)) stop("Missing columns in ", ad_fp, ": ", paste(miss_ad, collapse = ", "))
if (length(miss_cn)) stop("Missing columns in ", cn_fp, ": ", paste(miss_cn, collapse = ", "))

ad_clin$group <- "AD"
cn_clin$group <- "CN"

AD_subjects <- ad_clin$MR.ID
CN_subjects <- cn_clin$MR.ID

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
tsv_files <- list.files(pipeline_dir, pattern = "\\.tsv$", full.names = TRUE)
if (!length(tsv_files)) stop("No .tsv files found under: ", pipeline_dir)
tsv_base <- basename(tsv_files)

read_matrix_from_file <- function(fp) {
  m <- tryCatch(
    as.matrix(read.delim(fp, header = FALSE, sep = "\t")),
    error = function(e) { message(sprintf("[READ ERR] %s -> %s", basename(fp), e$message)); return(NULL) }
  )
  if (is.null(m)) return(NULL)
  suppressWarnings(mode(m) <- "numeric")
  m
}

## Generic subject TSV lookup (match only sub-OAS...; ignore session)
get_subject_matrix <- function(mrid) {
  ids <- parse_mrid(mrid)
  patt <- sprintf("sub-%s.*\\.tsv$", ids$subj)
  hits <- grep(patt, tsv_base, ignore.case = TRUE)

  if (!length(hits)) {
    message(sprintf("[MISS] %s -> no TSV found for subject sub-%s (pattern: %s)", mrid, ids$subj, patt))
    return(NULL)
  }
  if (length(hits) > 1) {
    message(sprintf("[MULTI] %s -> %d TSVs match subject sub-%s; taking first:\n  %s",
                    mrid, length(hits), ids$subj, tsv_base[hits[1]]))
  }
  read_matrix_from_file(tsv_files[hits[1]])
}

get_within_block <- function(mrid, nodes, label = "NET") {
  mat <- get_subject_matrix(mrid)
  if (is.null(mat)) return(NULL)
  needed <- max(nodes)
  if (needed > nrow(mat) || needed > ncol(mat)) {
    message(sprintf("[DIM] %s -> matrix is %s x %s; need >= %d for %s",
                    mrid, nrow(mat), ncol(mat), needed, label))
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
                    mrid, nrow(mat), ncol(mat), needed, label))
    return(NULL)
  }
  mat[nodes_A, nodes_B, drop = FALSE]
}

##############################################
## Fisher-z mean connectivity helpers (USE THESE ONLY)
##############################################
mean_within_conn_z <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  vals <- m[upper.tri(m, diag = FALSE)]
  mean(atanh(vals), na.rm = TRUE)
}

mean_between_conn_z <- function(m) {
  if (is.null(m)) return(NA_real_)
  if (!is.matrix(m)) m <- as.matrix(m)
  vals <- as.vector(m)
  vals <- pmin(pmax(vals, -0.999999), 0.999999)  # clamp
  mean(atanh(vals), na.rm = TRUE)
}

##############################################
## Compute FC (Fisher-z mean) per subject, per network
##############################################
net_defs <- list(
  dmn           = list(type = "within",  nodes = dmn_nodes),
  dan           = list(type = "within",  nodes = dan_nodes),
  fpn           = list(type = "within",  nodes = fpn_nodes),
  lim           = list(type = "within",  nodes = lim_nodes),
  van           = list(type = "within",  nodes = van_nodes),
  vis           = list(type = "within",  nodes = vis_nodes),
  som           = list(type = "within",  nodes = som_nodes),
  dmn_antpost   = list(type = "between", A = dmn_ant,  B = dmn_post),
  dmn_mpfc_pcc  = list(type = "between", A = dmn_mpfc, B = dmn_pcc)
)

all_subjects <- c(AD_subjects, CN_subjects)
fc_df <- data.frame(MR.ID = all_subjects, stringsAsFactors = FALSE)

for (net in names(net_defs)) {
  cat("\n========== FC:", net, "==========\n")
  def <- net_defs[[net]]

  fc_vals <- sapply(all_subjects, function(mrid) {
    if (def$type == "within") {
      blk <- get_within_block(mrid, nodes = def$nodes, label = net)
      mean_within_conn_z(blk)
    } else {
      blk <- get_between_block(mrid, nodes_A = def$A, nodes_B = def$B, label = net)
      mean_between_conn_z(blk)
    }
  })
  fc_df[[net]] <- as.numeric(fc_vals)
}

## Merge FC with clinical (AD + CN)
clin_all <- rbind(ad_clin, cn_clin)
dat_all  <- merge(clin_all, fc_df, by = "MR.ID", all.x = TRUE)

## Types
dat_all$group <- factor(dat_all$group, levels = c("CN","AD"))  # CN baseline
dat_all$sex <- as.factor(dat_all$sex)
dat_all$DeviceSerialNumber <- as.factor(dat_all$DeviceSerialNumber)

##############################################
## Standardized beta + p-value extractor
## - For AD/CN/ALL: returns beta/p for FC term
## - For INTER: returns beta/p for FC:groupAD interaction term
##############################################
std_beta_p <- function(df, y, x, covars = NULL) {
  vars_needed <- c(y, x, covars)
  d <- df[complete.cases(df[, vars_needed, drop = FALSE]), vars_needed, drop = FALSE]
  if (nrow(d) < 8) return(c(beta = NA_real_, pval = NA_real_))

  for (nm in names(d)) if (is.numeric(d[[nm]])) d[[nm]] <- as.numeric(scale(d[[nm]]))

  fml <- if (is.null(covars) || !length(covars)) {
    as.formula(sprintf("%s ~ %s", y, x))
  } else {
    as.formula(sprintf("%s ~ %s + %s", y, x, paste(covars, collapse = " + ")))
  }

  fit <- tryCatch(lm(fml, data = d), error = function(e) NULL)
  if (is.null(fit)) return(c(beta = NA_real_, pval = NA_real_))

  sm <- summary(fit)$coefficients
  if (!(x %in% rownames(sm))) return(c(beta = NA_real_, pval = NA_real_))
  c(beta = unname(sm[x, "Estimate"]), pval = unname(sm[x, "Pr(>|t|)"]))
}

std_beta_p_inter <- function(df, y, x, covars = NULL, group_var = "group") {
  vars_needed <- c(y, x, group_var, covars)
  d <- df[complete.cases(df[, vars_needed, drop = FALSE]), vars_needed, drop = FALSE]
  if (nrow(d) < 12) return(c(beta = NA_real_, pval = NA_real_))

  # Ensure group is factor with CN baseline, AD as second level (for term name consistency)
  d[[group_var]] <- factor(d[[group_var]], levels = c("CN","AD"))

  # Standardize numeric columns (including outcome + FC + numeric covars)
  for (nm in names(d)) if (is.numeric(d[[nm]])) d[[nm]] <- as.numeric(scale(d[[nm]]))

  fml <- if (is.null(covars) || !length(covars)) {
    as.formula(sprintf("%s ~ %s * %s", y, x, group_var))
  } else {
    as.formula(sprintf("%s ~ %s * %s + %s", y, x, group_var, paste(covars, collapse = " + ")))
  }

  fit <- tryCatch(lm(fml, data = d), error = function(e) NULL)
  if (is.null(fit)) return(c(beta = NA_real_, pval = NA_real_))

  sm <- summary(fit)$coefficients

  # Interaction term typically: x:groupAD
  term1 <- sprintf("%s:%sAD", x, group_var)
  term2 <- sprintf("%sAD:%s", group_var, x)  # just in case ordering flips
  term  <- if (term1 %in% rownames(sm)) term1 else if (term2 %in% rownames(sm)) term2 else NA_character_
  if (is.na(term)) return(c(beta = NA_real_, pval = NA_real_))

  c(beta = unname(sm[term, "Estimate"]), pval = unname(sm[term, "Pr(>|t|)"]))
}

##############################################
## Run models
##############################################
scores <- c("MMSE", "CDRSUM", "CDRTOT", "FAQ_total", "NPI_total_severity")  # no moca
covars <- c("age", "sex", "educ", "DeviceSerialNumber")

dat_ad <- subset(dat_all, group == "AD")
dat_cn <- subset(dat_all, group == "CN")

out <- list(pipeline_iteration = pipeline_name)

for (net in names(net_defs)) {
  for (sc in scores) {

    ## --- AD ---
    r0 <- std_beta_p(dat_ad, y = sc, x = net, covars = NULL)
    out[[sprintf("ad_%s_%s_nocov_beta", net, sc)]] <- r0["beta"]
    out[[sprintf("ad_%s_%s_nocov_pval", net, sc)]] <- r0["pval"]

    r1 <- std_beta_p(dat_ad, y = sc, x = net, covars = covars)
    out[[sprintf("ad_%s_%s_cov_beta", net, sc)]] <- r1["beta"]
    out[[sprintf("ad_%s_%s_cov_pval", net, sc)]] <- r1["pval"]

    ## --- CN ---
    r0 <- std_beta_p(dat_cn, y = sc, x = net, covars = NULL)
    out[[sprintf("cn_%s_%s_nocov_beta", net, sc)]] <- r0["beta"]
    out[[sprintf("cn_%s_%s_nocov_pval", net, sc)]] <- r0["pval"]

    r1 <- std_beta_p(dat_cn, y = sc, x = net, covars = covars)
    out[[sprintf("cn_%s_%s_cov_beta", net, sc)]] <- r1["beta"]
    out[[sprintf("cn_%s_%s_cov_pval", net, sc)]] <- r1["pval"]

    ## --- ALL (AD+CN pooled; no group term) ---
    r0 <- std_beta_p(dat_all, y = sc, x = net, covars = NULL)
    out[[sprintf("all_%s_%s_nocov_beta", net, sc)]] <- r0["beta"]
    out[[sprintf("all_%s_%s_nocov_pval", net, sc)]] <- r0["pval"]

    r1 <- std_beta_p(dat_all, y = sc, x = net, covars = covars)
    out[[sprintf("all_%s_%s_cov_beta", net, sc)]] <- r1["beta"]
    out[[sprintf("all_%s_%s_cov_pval", net, sc)]] <- r1["pval"]

    ## --- INTERACTION (AD vs CN slope difference): score ~ FC*group (+ covars) ---
    ri0 <- std_beta_p_inter(dat_all, y = sc, x = net, covars = NULL, group_var = "group")
    out[[sprintf("inter_%s_%s_nocov_beta", net, sc)]] <- ri0["beta"]
    out[[sprintf("inter_%s_%s_nocov_pval", net, sc)]] <- ri0["pval"]

    ri1 <- std_beta_p_inter(dat_all, y = sc, x = net, covars = covars, group_var = "group")
    out[[sprintf("inter_%s_%s_cov_beta", net, sc)]] <- ri1["beta"]
    out[[sprintf("inter_%s_%s_cov_pval", net, sc)]] <- ri1["pval"]
  }
}

final_df <- as.data.frame(out, stringsAsFactors = FALSE)

out_csv <- "within_network_correlation_AD_CN_ALL_INTER_summary.csv"
write.csv(final_df, out_csv, row.names = FALSE)
cat("\nDone. Wrote:", out_csv, "\n")
