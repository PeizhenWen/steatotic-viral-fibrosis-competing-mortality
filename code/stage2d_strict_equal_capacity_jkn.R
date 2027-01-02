#!/usr/bin/env Rscript
# Stage 2d R Cross-Check (Strict Equal-Capacity JKn):
# Independent verification of strict equal-capacity (20.00%, |ref - 0.20| < 1e-7)
# sensitivity & extra cases detected per 1,000 screened via survey::svydesign ->
# survey::as.svrepdesign(type = "JKn") -> survey::withReplicates using CDC WTPH2YR.

suppressPackageStartupMessages({
  library(survey)
  library(jsonlite)
  library(data.table)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- gsub("~\\+~", " ", sub("^--file=", "", args[grep("^--file=", args)]))
root_dir <- normalizePath(file.path(dirname(script_path), "..", ".."))
res_dir <- file.path(root_dir, "_WORK", "03_results")
in_csv <- file.path(res_dir, "derived", "vcte_analytic.csv")
py_json <- file.path(res_dir, "strict_equal_capacity_jkn.json")
out_json <- file.path(res_dir, "strict_equal_capacity_r_crosscheck.json")

dt <- fread(file = in_csv)
dt[, ap := tolower(as.character(analytic_primary)) %in% c("true", "1")]
val <- dt[ap == TRUE & cycle == "2021-2023"]
stopifnot(nrow(val) == 4714L)
stopifnot(sum(val$w_lab != val$w_mec) == 4714L)

exact_cap_ind <- function(score, w, target) {
  w_tot <- sum(w)
  target_w <- target * w_tot
  ord <- order(-score)
  s_ord <- score[ord]
  w_ord <- w[ord]
  ind_ord <- numeric(length(score))
  # Group exact ties
  rle_s <- rle(s_ord)
  ends <- cumsum(rle_s$lengths)
  starts <- c(1L, head(ends, -1L) + 1L)
  cum_w <- 0.0
  thr <- NA_real_
  for (k in seq_along(starts)) {
    idx <- starts[k]:ends[k]
    grp_w <- sum(w_ord[idx])
    if (cum_w + grp_w < target_w - 1e-12) {
      ind_ord[idx] <- 1.0
      cum_w <- cum_w + grp_w
    } else {
      rem <- max(0.0, target_w - cum_w)
      frac <- if (grp_w > 0) rem / grp_w else 0.0
      ind_ord[idx] <- frac
      thr <- s_ord[starts[k]]
      break
    }
  }
  ind <- numeric(length(score))
  ind[ord] <- ind_ord
  ref <- sum(w * ind) / w_tot
  stopifnot(abs(ref - target) < 1e-7)
  list(ind = ind, thr = thr, ref = ref)
}

des_ph <- svydesign(ids = ~SDMVPSU, strata = ~SDMVSTRA, weights = ~w_lab, data = val, nest = TRUE)
rep_ph <- as.svrepdesign(des_ph, type = "JKn", mse = TRUE)
df_val <- degf(rep_ph)
t_crit <- qt(0.975, df = df_val)

eval_r_target <- function(target, ycol) {
  y <- as.numeric(val[[ycol]] == 1)
  stat_fn <- function(w, data) {
    w_tot <- sum(w)
    wy <- sum(w * y)
    i_f <- exact_cap_ind(data$fib4, w, target)$ind
    i_s <- exact_cap_ind(data$safe, w, target)$ind
    i_a <- exact_cap_ind(data$apri, w, target)$ind
    i_n <- exact_cap_ind(data$nfs,  w, target)$ind
    sf <- sum(w * i_f * y) / wy
    ss <- sum(w * i_s * y) / wy
    sa <- sum(w * i_a * y) / wy
    sn <- sum(w * i_n * y) / wy
    df1 <- sum(w * i_f * y) / w_tot * 1000
    ds1 <- sum(w * i_s * y) / w_tot * 1000
    da1 <- sum(w * i_a * y) / w_tot * 1000
    dn1 <- sum(w * i_n * y) / w_tot * 1000
    c(
      sens_fib4 = sf, sens_safe = ss, sens_apri = sa, sens_nfs = sn,
      det_fib4 = df1, det_safe = ds1, det_apri = da1, det_nfs = dn1,
      dsens_safe_fib4 = ss - sf, dsens_nfs_fib4 = sn - sf, dsens_nfs_safe = sn - ss,
      ddet_safe_fib4 = ds1 - df1, ddet_nfs_fib4 = dn1 - df1, ddet_nfs_safe = dn1 - ds1
    )
  }
  wr <- withReplicates(rep_ph, stat_fn, return.replicates = TRUE)
  est <- as.numeric(wr$theta)
  names(est) <- names(wr$theta)
  se <- as.numeric(SE(wr))
  names(se) <- names(wr$theta)
  lo <- est - t_crit * se
  hi <- est + t_crit * se
  pval <- 2 * pt(-abs(est / se), df = df_val)
  list(est = as.list(est), se = as.list(se), lo = as.list(lo), hi = as.list(hi), p = as.list(pval))
}

r_out <- list(
  method = "survey::svydesign -> as.svrepdesign(type='JKn') -> withReplicates (WTPH2YR)",
  n_val = nrow(val),
  df = df_val,
  strict_20pct = list(
    lsm12 = eval_r_target(0.20, "lsm12"),
    lsm15 = eval_r_target(0.20, "lsm15")
  ),
  strict_10pct = list(
    lsm12 = eval_r_target(0.10, "lsm12"),
    lsm15 = eval_r_target(0.10, "lsm15")
  ),
  strict_30pct = list(
    lsm12 = eval_r_target(0.30, "lsm12"),
    lsm15 = eval_r_target(0.30, "lsm15")
  )
)

# Compare against Python JSON if present
if (file.exists(py_json)) {
  py <- fromJSON(py_json)
  checks <- list()
  for (ycol in c("lsm12", "lsm15")) {
    pblk <- py$primary_wtph2yr_2021_2023$strict_20pct[[ycol]]
    rblk <- r_out$strict_20pct[[ycol]]
    pairs <- list(
      c("sens_fib4", pblk$`FIB-4`$sensitivity$est, pblk$`FIB-4`$sensitivity$se),
      c("sens_safe", pblk$SAFE$sensitivity$est, pblk$SAFE$sensitivity$se),
      c("sens_nfs",  pblk$NFS$sensitivity$est, pblk$NFS$sensitivity$se),
      c("dsens_safe_fib4", pblk$contrasts$`SAFE_minus_FIB-4_sensitivity_diff`$est, pblk$contrasts$`SAFE_minus_FIB-4_sensitivity_diff`$se),
      c("ddet_safe_fib4",  pblk$contrasts$`SAFE_minus_FIB-4_extra_detected_per_1000`$est, pblk$contrasts$`SAFE_minus_FIB-4_extra_detected_per_1000`$se)
    )
    for (pr in pairs) {
      k <- pr[[1]]
      pe <- as.numeric(pr[[2]]); ps <- as.numeric(pr[[3]])
      re <- as.numeric(rblk$est[[k]]); rs <- as.numeric(rblk$se[[k]])
      checks[[paste0(ycol, "_", k)]] <- list(
        py_est = pe, r_est = re, abs_diff_est = abs(pe - re),
        py_se = ps, r_se = rs, abs_diff_se = abs(ps - rs)
      )
    }
  }
  max_est_diff <- max(sapply(checks, function(x) x$abs_diff_est))
  max_se_diff <- max(sapply(checks, function(x) x$abs_diff_se))
  r_out$python_vs_r_parity <- list(
    n_metrics = length(checks),
    max_abs_diff_est = max_est_diff,
    max_abs_diff_se = max_se_diff,
    all_passed = (max_est_diff < 1e-10 && max_se_diff < 1e-6),
    details = checks
  )
  cat(sprintf("R survey::withReplicates PARITY CHECK: n=%d, max|diff_est|=%.2e, max|diff_se|=%.2e, PASS=%s\n",
              length(checks), max_est_diff, max_se_diff, r_out$python_vs_r_parity$all_passed))
}

write_json(r_out, out_json, auto_unbox = TRUE, pretty = TRUE, digits = 10)
cat(sprintf("Saved %s\n", out_json))
