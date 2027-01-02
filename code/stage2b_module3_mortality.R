#!/usr/bin/env Rscript
# Stage 2b — Module 3: Strictly Non-Overlapping NHANES 1999-2016 (9 cycles, through Dec 31, 2019)
# Complex-survey weighted Cox & Fine-Gray competing-risk mortality validation of FIB-4 vs SAFE vs APRI vs NFS.
# Pre-computes exact IPCW Fine-Gray datasets once per cause + proper NCHS domain subsetting on full svydesign.

suppressPackageStartupMessages({
  library(survival)
  library(survey)
  library(splines)
  library(jsonlite)
  library(data.table)
})

options(survey.lonely.psu = "adjust")

args <- commandArgs(trailingOnly = FALSE)
script_path <- gsub("~\\+~", " ", sub("^--file=", "", args[grep("^--file=", args)]))
root_dir <- normalizePath(file.path(dirname(script_path), "..", ".."))
res_dir <- file.path(root_dir, "_WORK", "03_results")
in_csv <- file.path(res_dir, "derived", "mortality_analytic.csv")
out_json <- file.path(res_dir, "module3_results.json")

t0 <- proc.time()[3]
dt <- fread(in_csv)
cat(sprintf("Loaded mortality cohort: N=%d, deaths=%d\n", nrow(dt), sum(dt$dead)))

dt[, stratum_uid := paste0(cycle_start, "_", SDMVSTRA)]
dt[, psu_uid := paste0(stratum_uid, "_", SDMVPSU)]
dt[, cycle_num := (cycle_start - 2007) / 2.0]
dt[, race4 := factor(race4, levels = c("Non-Hispanic White", "Non-Hispanic Black", "Hispanic", "Other/Multiracial"))]
dt[, smoke := factor(ifelse(smoke == "missing", "never", as.character(smoke)), levels = c("never", "former", "current"))]
dt[, alc_cat := factor(alc_cat, levels = c("low", "moderate", "heavy", "missing"))]
dt[, viral_num := as.integer(tolower(as.character(viral)) %in% c("true", "1"))]
dt[, t2dm_num := as.integer(tolower(as.character(t2dm)) %in% c("true", "1"))]
dt[, obese_num := as.integer(tolower(as.character(obese)) %in% c("true", "1"))]
dt[, phenotype := factor(phenotype, levels = c("concordant_low", "fib4_low_safe_pos", "fib4_pos_safe_low", "concordant_pos"))]
dt[, safe_cat := factor(safe_cat, levels = c("low", "intermediate", "high"))]
dt[, fib4_cat := factor(fib4_cat, levels = c("low", "indeterminate", "high"))]
dt[, apri_cat := factor(apri_cat, levels = c("low", "intermediate", "high"))]
dt[, nfs_cat := factor(nfs_cat, levels = c("low", "indeterminate", "high"))]

dt[, pheno5 := fifelse(
  fib4 < 1.30 & safe < 0, "concordant_low",
  fifelse(fib4 < 1.30 & safe >= 0 & safe < 100, "fib4_low_safe_int",
  fifelse(fib4 < 1.30 & safe >= 100, "fib4_low_safe_high",
  fifelse(fib4 >= 1.30 & safe < 0, "fib4_pos_safe_low", "concordant_pos")))
)]
dt[, pheno5 := factor(pheno5, levels = c("concordant_low", "fib4_low_safe_int", "fib4_low_safe_high", "fib4_pos_safe_low", "concordant_pos"))]

dt[, fib4_age_pos := as.integer((age >= 65 & fib4 >= 2.0) | (age < 65 & fib4 >= 1.30))]
dt[, pheno_ageadj := fifelse(
  fib4_age_pos == 0 & safe < 0, "concordant_low",
  fifelse(fib4_age_pos == 0 & safe >= 0, "fib4_low_safe_pos",
  fifelse(fib4_age_pos == 1 & safe < 0, "fib4_pos_safe_low", "concordant_pos"))
)]
dt[, pheno_ageadj := factor(pheno_ageadj, levels = c("concordant_low", "fib4_low_safe_pos", "fib4_pos_safe_low", "concordant_pos"))]

dt[, fib4_low_flag := as.integer(fib4 < 1.30)]
dt[, safe_pos := factor(ifelse(safe >= 0, "safe_ge0", "safe_lt0"), levels = c("safe_lt0", "safe_ge0"))]
dt[, safe_tier := factor(fifelse(safe < 0, "lt0", fifelse(safe < 100, "0_99", "ge100")), levels = c("lt0", "0_99", "ge100"))]
dt[, time_m := ifelse(time <= 0, 0.5, as.numeric(time))]

# Precompute 3-df natural spline basis for age so every model & Fine-Gray dataset uses identical smooth age basis
age_ns <- ns(dt$age, df = 3)
dt[, age_s1 := age_ns[, 1]]
dt[, age_s2 := age_ns[, 2]]
dt[, age_s3 := age_ns[, 3]]

calc_evalue <- function(est, lo, hi, common = FALSE) {
  ev_fn <- function(rr) {
    if (is.na(rr) || rr <= 0) return(NA_real_)
    r <- ifelse(rr < 1, 1 / rr, rr)
    r + sqrt(r * (r - 1))
  }
  rr_est <- est
  rr_bound <- ifelse(est >= 1, lo, hi)
  if (common) {
    tr <- function(h) {
      if (is.na(h) || h <= 0) return(NA_real_)
      (1 - 0.5^sqrt(h)) / (1 - 0.5^(1 / sqrt(h)))
    }
    rr_est <- tr(est)
    rr_bound <- tr(rr_bound)
  }
  pt_ev <- ev_fn(rr_est)
  ci_ev <- if ((est >= 1 && lo <= 1) || (est < 1 && hi >= 1)) 1.0 else ev_fn(rr_bound)
  list(point = pt_ev, ci_limit = ci_ev)
}

extract_terms <- function(fit, prefix) {
  cf <- coef(fit)
  vc <- vcov(fit)
  se <- sqrt(diag(vc))
  idx <- grep(paste0("^", prefix), names(cf))
  out <- list()
  for (i in idx) {
    nm <- sub(paste0("^", prefix), "", names(cf)[i])
    b <- as.numeric(cf[i])
    s <- as.numeric(se[i])
    hr <- exp(b)
    lo <- exp(b - 1.96 * s)
    hi <- exp(b + 1.96 * s)
    p <- 2 * pnorm(-abs(b / s))
    out[[nm]] <- list(
      hr = hr, lo = lo, hi = hi, p = p, log_hr = b, se = s,
      evalue_standard = calc_evalue(hr, lo, hi, common = FALSE),
      evalue_common_gt15pct = calc_evalue(hr, lo, hi, common = TRUE)
    )
  }
  out
}

des_all <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~wt, data = dt, nest = TRUE)
# 2015-2016 public-use file collapses UCOD_LEADING to 001/002/010. Cause-specific models use 1999-2014 only.
dt_h <- dt[cycle_start <= 2013]
des_h <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~wt, data = dt_h, nest = TRUE)
R <- list()
R$design <- list(
  n = nrow(dt),
  deaths = sum(dt$dead),
  person_years = sum(dt$time) / 12.0,
  median_followup_months = median(dt$time),
  iqr_followup_months = as.numeric(quantile(dt$time, c(0.25, 0.75))),
  max_followup_months = max(dt$time),
  n_strata = length(unique(dt$stratum_uid)),
  n_psu = length(unique(dt$psu_uid)),
  df = degf(des_all),
  weighted_population = sum(dt$wt),
  n_harmonized_cause = nrow(dt_h),
  deaths_harmonized_cause = sum(dt_h$dead),
  person_years_harmonized_cause = sum(dt_h$time) / 12.0,
  n_at_risk_120m = sum(dt$time_m >= 120),
  n_at_risk_240m = sum(dt$time_m >= 240),
  at_risk_240m_by_cycle = as.list(table(dt[time_m >= 240, as.character(cycle_start)])),
  cause_specific_cohort = "NHANES 1999-2014. The 2015-2016 public-use file records only UCOD_LEADING 001, 002 and 010, so diabetes, stroke and other specific causes cannot be separated from residual mortality.",
  ten_year_cohort = "Examinations in 1999-2008, administratively censored at 120 months. Every linked adult in these cycles had potential follow-up of at least 130 months through 31 December 2019."
)

# 1. Baseline characteristics overall & by 4 phenotypes
wmean_ci <- function(design, formula) {
  m <- svymean(formula, design, na.rm = TRUE)
  ci <- confint(m)
  list(est = as.numeric(coef(m)[1]), se = as.numeric(SE(m)[1]), lo = as.numeric(ci[1, 1]), hi = as.numeric(ci[1, 2]))
}
wquant <- function(design, formula) {
  q <- svyquantile(formula, design, quantiles = c(0.25, 0.5, 0.75), na.rm = TRUE, ci = FALSE)
  as.numeric(q[[1]])
}
baseline_summary <- function(sub_dt, sub_des) {
  list(
    n = nrow(sub_dt),
    deaths = sum(sub_dt$dead),
    deaths_cv = sum(sub_dt$cause == "cardiovascular"),
    deaths_cancer = sum(sub_dt$cause == "cancer"),
    deaths_residual = sum(sub_dt$cause == "residual"),
    deaths_diabetes = sum(sub_dt$cause == "diabetes"),
    deaths_other = sum(sub_dt$cause == "other_leading"),
    person_years = sum(sub_dt$time) / 12.0,
    weighted_share = sum(sub_dt$wt) / sum(dt$wt),
    age_mean = wmean_ci(sub_des, ~age),
    age_median_iqr = wquant(sub_des, ~age),
    age_ge65 = wmean_ci(sub_des, ~as.numeric(age >= 65)),
    male = wmean_ci(sub_des, ~male),
    nh_white = wmean_ci(sub_des, ~as.numeric(race4 == "Non-Hispanic White")),
    nh_black = wmean_ci(sub_des, ~as.numeric(race4 == "Non-Hispanic Black")),
    hispanic = wmean_ci(sub_des, ~as.numeric(race4 == "Hispanic")),
    other_race = wmean_ci(sub_des, ~as.numeric(race4 == "Other/Multiracial")),
    bmi_median_iqr = wquant(sub_des, ~BMXBMI),
    obese = wmean_ci(sub_des, ~obese_num),
    t2dm = wmean_ci(sub_des, ~t2dm_num),
    viral = wmean_ci(sub_des, ~viral_num),
    alc_modheavy = wmean_ci(sub_des, ~as.numeric(alc_cat %in% c("moderate", "heavy"))),
    current_smoke = wmean_ci(sub_des, ~as.numeric(smoke == "current")),
    fib4_median_iqr = wquant(sub_des, ~fib4),
    safe_median_iqr = wquant(sub_des, ~safe),
    apri_median_iqr = wquant(sub_des, ~apri),
    nfs_median_iqr = wquant(sub_des, ~nfs),
    crude_rate_per_1000py = 1000.0 * sum(sub_dt$wt * sub_dt$dead) / sum(sub_dt$wt * (sub_dt$time / 12.0))
  )
}
R$baseline <- list(overall = baseline_summary(dt, des_all))
for (ph in levels(dt$phenotype)) {
  R$baseline[[ph]] <- baseline_summary(dt[phenotype == ph], subset(des_all, phenotype == ph))
}
cat(sprintf("[%.1fs] Baseline done.\n", proc.time()[3] - t0))

# 2. Weighted Aalen-Johansen Cumulative Incidence Functions (CIF)
dt[, mstate := factor(
  fifelse(dead == 0, "censor",
  fifelse(cause == "cardiovascular", "cardiovascular",
  fifelse(cause == "cancer", "cancer",
  fifelse(cause == "residual", "residual",
  fifelse(cause == "diabetes", "diabetes", "other_leading"))))),
  levels = c("censor", "cardiovascular", "cancer", "residual", "diabetes", "other_leading")
)]

compute_cif_group <- function(df, grp_col, times_mo = c(60, 120, 180, 240), grid_mo = seq(0, 240, by = 6)) {
  levs <- levels(df[[grp_col]])
  res <- list()
  for (lv in levs) {
    sub <- df[get(grp_col) == lv]
    sf_all <- survfit(Surv(time_m, dead) ~ 1, data = sub, weights = wt, cluster = psu_uid)
    s_all_t <- summary(sf_all, times = times_mo, extend = TRUE)
    s_all_g <- summary(sf_all, times = grid_mo, extend = TRUE)
    sf_cr <- survfit(Surv(time_m, mstate) ~ 1, data = sub, weights = wt, cluster = psu_uid)
    s_cr_t <- summary(sf_cr, times = times_mo, extend = TRUE)
    s_cr_g <- summary(sf_cr, times = grid_mo, extend = TRUE)
    states <- sf_cr$states
    out_lv <- list(
      n = nrow(sub), deaths = sum(sub$dead),
      all_cause = list(
        at_years = setNames(lapply(seq_along(times_mo), function(k) {
          est <- 1 - s_all_t$surv[k]; se <- s_all_t$std.err[k]
          list(est = est, se = se, lo = max(0, est - 1.96 * se), hi = min(1, est + 1.96 * se), n_risk = s_all_t$n.risk[k])
        }), paste0("yr", times_mo / 12)),
        grid_months = grid_mo, grid_cif = as.numeric(1 - s_all_g$surv)
      )
    )
    for (st in c("cardiovascular", "cancer", "residual", "diabetes")) {
      j <- match(st, states)
      if (!is.na(j)) {
        out_lv[[st]] <- list(
          at_years = setNames(lapply(seq_along(times_mo), function(k) {
            est <- s_cr_t$pstate[k, j]; se <- s_cr_t$std.err[k, j]
            list(est = est, se = se, lo = max(0, est - 1.96 * se), hi = min(1, est + 1.96 * se))
          }), paste0("yr", times_mo / 12)),
          grid_months = grid_mo, grid_cif = as.numeric(s_cr_g$pstate[, j])
        )
      }
    }
    res[[lv]] <- out_lv
  }
  res
}

R$cif <- list(
  phenotype = compute_cif_group(dt, "phenotype"),
  pheno5 = compute_cif_group(dt, "pheno5"),
  safe_cat = compute_cif_group(dt, "safe_cat"),
  fib4_cat = compute_cif_group(dt, "fib4_cat"),
  apri_cat = compute_cif_group(dt, "apri_cat")
)
dt_h <- dt[cycle_start <= 2013]
R$cif_harmonized <- list(phenotype = compute_cif_group(dt_h, "phenotype"))
cat(sprintf("[%.1fs] CIFs done.\n", proc.time()[3] - t0))

# 2b. Exact unweighted event counts and unweighted at-risk counts at 10, 15, and 20 years for Table S8
compute_cif_counts <- function(df, times_mo = c(120, 180, 240)) {
  res <- list()
  for (ph in levels(df$phenotype)) {
    sub <- df[phenotype == ph]
    row <- list(n = nrow(sub), total_deaths = sum(sub$dead))
    for (tm in times_mo) {
      yk <- paste0("yr", tm / 12)
      sub_t <- sub[dead == 1 & time_m <= tm]
      row[[yk]] <- list(
        n_at_risk = sum(sub$time_m >= tm),
        deaths_all = nrow(sub_t),
        deaths_cv = sum(sub_t$cause == "cardiovascular"),
        deaths_residual = sum(sub_t$cause == "residual"),
        deaths_cancer = sum(sub_t$cause == "cancer"),
        deaths_diabetes = sum(sub_t$cause == "diabetes")
      )
    }
    res[[ph]] <- row
  }
  res
}
R$cif_event_counts <- list(
  all_cause_1999_2016 = compute_cif_counts(dt, c(120, 180, 240)),
  harmonized_1999_2014 = compute_cif_counts(dt_h, c(120, 180, 240))
)
R$baseline_harmonized <- list(
  overall = list(n = nrow(dt_h), deaths = sum(dt_h$dead)),
  by_phenotype = setNames(lapply(levels(dt_h$phenotype), function(ph) {
    sub <- dt_h[phenotype == ph]
    list(n = nrow(sub), deaths = sum(sub$dead),
         deaths_cv = sum(sub$cause == "cardiovascular"),
         deaths_residual = sum(sub$cause == "residual"),
         deaths_cancer = sum(sub$cause == "cancer"),
         deaths_diabetes = sum(sub$cause == "diabetes"),
         deaths_accidents = sum(sub$UCOD == 4, na.rm = TRUE))
  }), levels(dt_h$phenotype)),
  by_pheno5 = setNames(lapply(levels(dt_h$pheno5), function(ph) {
    sub <- dt_h[pheno5 == ph]
    list(n = nrow(sub), deaths = sum(sub$dead),
         deaths_cv = sum(sub$cause == "cardiovascular"),
         deaths_residual = sum(sub$cause == "residual"),
         deaths_cancer = sum(sub$cause == "cancer"),
         deaths_diabetes = sum(sub$cause == "diabetes"))
  }), levels(dt_h$pheno5))
)

# 3. Pre-build Fine-Gray datasets once per cause on the harmonized 1999-2014 cohort.
dt[, pheno_nfs := fifelse(
  fib4 < 1.30 & nfs < -1.455, "concordant_low",
  fifelse(fib4 < 1.30 & nfs >= -1.455, "fib4_low_nfs_pos",
  fifelse(fib4 >= 1.30 & nfs < -1.455, "fib4_pos_nfs_low", "concordant_pos"))
)]
dt[, pheno_nfs := factor(pheno_nfs, levels = c("concordant_low", "fib4_low_nfs_pos", "fib4_pos_nfs_low", "concordant_pos"))]
dt_h <- dt[cycle_start <= 2013]

fg_vars <- c("phenotype", "pheno5", "pheno_ageadj", "pheno_nfs", "safe_cat", "fib4_cat", "apri_cat", "nfs_cat",
             "fib4_low_flag", "safe_pos", "safe_tier", "age", "age_s1", "age_s2", "age_s3",
             "male", "race4", "smoke", "alc_cat", "viral_num", "cycle_num", "BMXBMI", "t2dm_num",
             "obese_num", "period", "stratum_uid", "psu_uid", "SEQN")
fg_rhs <- paste(fg_vars, collapse = " + ")
cov_age_sex <- "age_s1 + age_s2 + age_s3 + male"
cov_primary <- "age_s1 + age_s2 + age_s3 + male + race4 + smoke + alc_cat + viral_num + cycle_num"
cov_metab   <- paste(cov_primary, "+ BMXBMI + t2dm_num")

causes <- c("cardiovascular", "cancer", "residual", "diabetes")
des_fg_list <- list()
for (cname in causes) {
  d <- copy(dt_h)
  d[, ev := factor(fifelse(dead == 0, "censor", fifelse(cause == cname, "target", "compete")),
                   levels = c("censor", "target", "compete"))]
  fg <- finegray(as.formula(paste("Surv(time_m, ev) ~", fg_rhs)), data = d, etype = "target", weights = wt, id = SEQN)
  des_fg_list[[cname]] <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~fgwt, data = fg, nest = TRUE)
  cat(sprintf("[%.1fs] Built Fine-Gray svydesign for %s (%d rows)\n", proc.time()[3] - t0, cname, nrow(fg)))
}

# Helper to fit all-cause, cause-specific, and Fine-Gray on prebuilt designs
fit_full_models <- function(exposure_var, cov_str, include_age_sex = FALSE) {
  res <- list()
  f_ac <- svycoxph(as.formula(paste("Surv(time_m, dead) ~", exposure_var, "+", cov_str)), design = des_all)
  if (include_age_sex) {
    f_ac1 <- svycoxph(as.formula(paste("Surv(time_m, dead) ~", exposure_var, "+", cov_age_sex)), design = des_all)
    res$all_cause <- list(age_sex = extract_terms(f_ac1, exposure_var), multivariable = extract_terms(f_ac, exposure_var))
  } else {
    res$all_cause <- list(multivariable = extract_terms(f_ac, exposure_var))
  }
  for (cname in causes) {
    dcs <- copy(dt_h)
    dcs[, ev_cs := as.integer(cause == cname)]
    des_cs <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~wt, data = dcs, nest = TRUE)
    cs2 <- svycoxph(as.formula(paste("Surv(time_m, ev_cs) ~", exposure_var, "+", cov_str)), design = des_cs)
    fg2 <- svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~", exposure_var, "+", cov_str)), design = des_fg_list[[cname]])
    if (include_age_sex) {
      cs1 <- svycoxph(as.formula(paste("Surv(time_m, ev_cs) ~", exposure_var, "+", cov_age_sex)), design = des_cs)
      fg1 <- svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~", exposure_var, "+", cov_age_sex)), design = des_fg_list[[cname]])
      res[[cname]] <- list(
        cause_specific_age_sex = extract_terms(cs1, exposure_var),
        cause_specific_multivariable = extract_terms(cs2, exposure_var),
        fine_gray_age_sex = extract_terms(fg1, exposure_var),
        fine_gray_multivariable = extract_terms(fg2, exposure_var)
      )
    } else {
      res[[cname]] <- list(
        cause_specific_multivariable = extract_terms(cs2, exposure_var),
        fine_gray_multivariable = extract_terms(fg2, exposure_var)
      )
    }
  }
  cat(sprintf("[%.1fs] Models finished for %s\n", proc.time()[3] - t0, exposure_var))
  res
}

R$models_phenotype <- fit_full_models("phenotype", cov_primary, include_age_sex = TRUE)
R$models_pheno5    <- fit_full_models("pheno5", cov_primary, include_age_sex = FALSE)
R$models_tiers <- list(
  safe = fit_full_models("safe_cat", cov_primary, include_age_sex = FALSE),
  fib4 = fit_full_models("fib4_cat", cov_primary, include_age_sex = FALSE),
  apri = fit_full_models("apri_cat", cov_primary, include_age_sex = FALSE),
  nfs  = fit_full_models("nfs_cat",  cov_primary, include_age_sex = FALSE)
)

# 4. Discrimination (weighted concordance / Harrell's C)
wconcordance <- function(df, score_col, cause_name = "all") {
  ev <- if (cause_name == "all") df$dead else as.integer(df$cause == cause_name)
  cc <- concordance(Surv(time_m, ev) ~ get(score_col), data = df, weights = wt, reverse = TRUE)
  c_est <- as.numeric(cc$concordance); se <- sqrt(as.numeric(cc$var))
  list(c_index = c_est, se = se, lo = c_est - 1.96 * se, hi = min(1, c_est + 1.96 * se))
}
R$c_index <- list()
for (out_nm in c("all", causes)) {
  src <- if (out_nm == "all") dt else dt_h
  R$c_index[[out_nm]] <- list()
  for (sc in c("fib4", "safe", "apri", "nfs")) R$c_index[[out_nm]][[sc]] <- wconcordance(src, sc, out_nm)
}
cat(sprintf("[%.1fs] Concordance done.\n", proc.time()[3] - t0))

# 5. High-risk subgroups WITHIN FIB-4 < 1.30 using proper NCHS domain subsetting on des_all and des_fg_list!
sub_conds <- list(
  overall_fib4_lt130 = quote(fib4_low_flag == 1),
  t2dm               = quote(fib4_low_flag == 1 & t2dm_num == 1),
  no_t2dm            = quote(fib4_low_flag == 1 & t2dm_num == 0),
  obese              = quote(fib4_low_flag == 1 & obese_num == 1),
  non_obese          = quote(fib4_low_flag == 1 & obese_num == 0),
  alc_modheavy       = quote(fib4_low_flag == 1 & alc_cat %in% c("moderate", "heavy")),
  age_lt65           = quote(fib4_low_flag == 1 & age < 65),
  age_ge65           = quote(fib4_low_flag == 1 & age >= 65)
)
R$fib4_low_subgroups <- list()
for (sg in names(sub_conds)) {
  cond <- sub_conds[[sg]]
  sd <- dt[eval(cond)]
  sdes <- subset(des_all, eval(cond))
  cov_sg <- if (sg %in% c("age_lt65", "age_ge65")) {
    "age + male + race4 + smoke + alc_cat + viral_num + cycle_num"
  } else if (sg == "alc_modheavy") {
    "age + male + race4 + smoke + cycle_num"
  } else {
    cov_primary
  }
  safe_fit <- function(form_str, des_obj, pref) {
    tryCatch(extract_terms(svycoxph(as.formula(form_str), design = des_obj), pref),
             error = function(e) {
               # Fallback without viral/alc if sparse subgroup has 0 events in a covariate level
               f2 <- sub("\\+ alc_cat ", "", sub("\\+ viral_num ", "", form_str))
               tryCatch(extract_terms(svycoxph(as.formula(f2), design = des_obj), pref), error = function(e2) NULL)
             })
  }
  R$fib4_low_subgroups[[sg]] <- list(
    n = nrow(sd), n_harmonized_cause = nrow(dt_h[eval(cond)]),
    n_safe_ge0 = sum(sd$safe >= 0), n_safe_ge100 = sum(sd$safe >= 100),
    deaths = sum(sd$dead), deaths_cv = sum(sd$cause == "cardiovascular"),
    deaths_cancer = sum(sd$cause == "cancer"), deaths_residual = sum(sd$cause == "residual"),
    all_cause_safe_ge0 = safe_fit(paste("Surv(time_m, dead) ~ safe_pos +", cov_sg), sdes, "safe_pos"),
    all_cause_safe_tier = safe_fit(paste("Surv(time_m, dead) ~ safe_tier +", cov_sg), sdes, "safe_tier"),
    fine_gray_cv = safe_fit(paste("Surv(fgstart, fgstop, fgstatus) ~ safe_pos +", cov_sg), subset(des_fg_list[["cardiovascular"]], eval(cond)), "safe_pos"),
    fine_gray_cancer = safe_fit(paste("Surv(fgstart, fgstop, fgstatus) ~ safe_pos +", cov_sg), subset(des_fg_list[["cancer"]], eval(cond)), "safe_pos"),
    fine_gray_residual = safe_fit(paste("Surv(fgstart, fgstop, fgstatus) ~ safe_pos +", cov_sg), subset(des_fg_list[["residual"]], eval(cond)), "safe_pos")
  )
}
cat(sprintf("[%.1fs] FIB-4 < 1.30 subgroups done.\n", proc.time()[3] - t0))

# 6. Sensitivity analyses
R$sensitivity <- list()

# (a) 1-yr and 2-yr landmarks
for (lm_mo in c(12, 24)) {
  dlm <- dt[time_m > lm_mo]
  dlm[, time_lm := time_m - lm_mo]
  des_lm <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~wt, data = dlm, nest = TRUE)
  f_ac <- svycoxph(as.formula(paste("Surv(time_lm, dead) ~ phenotype +", cov_primary)), design = des_lm)
  dlm_h <- dt_h[time_m > lm_mo]
  dlm_h[, time_lm := time_m - lm_mo]
  fg_out <- list()
  for (cname in c("cardiovascular", "cancer", "residual", "diabetes")) {
    d <- copy(dlm_h)
    d[, ev := factor(fifelse(dead == 0, "censor", fifelse(cause == cname, "target", "compete")), levels = c("censor", "target", "compete"))]
    fg <- finegray(as.formula(paste("Surv(time_lm, ev) ~ phenotype +", cov_primary, "+ stratum_uid + psu_uid + SEQN")),
                   data = d, etype = "target", weights = wt, id = SEQN)
    dfg <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~fgwt, data = fg, nest = TRUE)
    fg_out[[cname]] <- extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_primary)), design = dfg), "phenotype")
  }
  R$sensitivity[[paste0("landmark_", lm_mo / 12, "yr")]] <- list(
    n = nrow(dlm), n_cause_harmonized = nrow(dlm_h), deaths = sum(dlm$dead), deaths_cause_harmonized = sum(dlm_h$dead),
    all_cause = extract_terms(f_ac, "phenotype"),
    fine_gray_cv = fg_out$cardiovascular,
    fine_gray_cancer = fg_out$cancer,
    fine_gray_residual = fg_out$residual,
    fine_gray_diabetes = fg_out$diabetes
  )
}
cat(sprintf("[%.1fs] Landmarks done.\n", proc.time()[3] - t0))

# (b) Additional BMI + T2DM adjustment (uses prebuilt des_fg_list!)
R$sensitivity$adjusted_bmi_t2dm <- list(
  all_cause = extract_terms(svycoxph(as.formula(paste("Surv(time_m, dead) ~ phenotype +", cov_metab)), design = des_all), "phenotype"),
  fine_gray_cv = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_metab)), design = des_fg_list[["cardiovascular"]]), "phenotype"),
  fine_gray_cancer = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_metab)), design = des_fg_list[["cancer"]]), "phenotype"),
  fine_gray_residual = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_metab)), design = des_fg_list[["residual"]]), "phenotype"),
  fine_gray_diabetes = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_metab)), design = des_fg_list[["diabetes"]]), "phenotype"),
  note = "BMI and diabetes are components of SAFE. These models ask whether FIB-4/SAFE discordance carries an association beyond those metabolic inputs. Cause-specific fits use the 1999-2014 cohort; all-cause uses 1999-2016."
)

# (c) Age-adjusted FIB-4 (>=2.0 if >=65) discordance (uses prebuilt des_fg_list!)
R$sensitivity$age_adjusted_fib4_discordance <- list(
  counts = as.list(table(dt$pheno_ageadj)),
  all_cause = extract_terms(svycoxph(as.formula(paste("Surv(time_m, dead) ~ pheno_ageadj +", cov_primary)), design = des_all), "pheno_ageadj"),
  fine_gray_cv = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_ageadj +", cov_primary)), design = des_fg_list[["cardiovascular"]]), "pheno_ageadj"),
  fine_gray_cancer = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_ageadj +", cov_primary)), design = des_fg_list[["cancer"]]), "pheno_ageadj"),
  fine_gray_residual = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_ageadj +", cov_primary)), design = des_fg_list[["residual"]]), "pheno_ageadj")
)

# (d) Period split (1999-2006 vs 2007-2016) via domain subsetting
R$sensitivity$by_period <- list()
for (per in c("1999-2006", "2007-2016")) {
  dp <- dt[period == per]
  des_p <- subset(des_all, period == per)
  des_fg_re_p <- subset(des_fg_list[["residual"]], period == per)
  R$sensitivity$by_period[[per]] <- list(
    n = nrow(dp), deaths = sum(dp$dead),
    all_cause = extract_terms(svycoxph(as.formula(paste("Surv(time_m, dead) ~ phenotype +", cov_primary)), design = des_p), "phenotype"),
    fine_gray_residual = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_primary)), design = des_fg_re_p), "phenotype")
  )
}
# (e) v2.0 Symmetric NFS discordance audit (FIB-4 <1.30 / NFS >= -1.455 vs concordant low) & Negative Control (Accidents UCOD == 4)
d_acc <- copy(dt_h)
d_acc[, ev := factor(fifelse(dead == 0, "censor", fifelse(!is.na(UCOD) & UCOD == 4, "target", "compete")),
                     levels = c("censor", "target", "compete"))]
fg_acc <- finegray(as.formula(paste("Surv(time_m, ev) ~", fg_rhs)), data = d_acc, etype = "target", weights = wt, id = SEQN)
des_fg_acc <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~fgwt, data = fg_acc, nest = TRUE)

des_all <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~wt, data = dt, nest = TRUE)
R$sensitivity$negative_control_accidents <- list(
  ucod_code = 4,
  events_1999_2014 = sum(dt_h$UCOD == 4, na.rm = TRUE),
  safe_phenotype_primary = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_primary)), design = des_fg_acc), "phenotype"),
  safe_phenotype_bmi_t2dm = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_metab)), design = des_fg_acc), "phenotype"),
  nfs_phenotype_primary = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_primary)), design = des_fg_acc), "pheno_nfs"),
  nfs_phenotype_bmi_t2dm = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_metab)), design = des_fg_acc), "pheno_nfs")
)

R$sensitivity$nfs_discordance_audit <- list(
  counts_all = as.list(table(dt$pheno_nfs)),
  counts_harmonized = as.list(table(dt_h$pheno_nfs)),
  deaths_all = as.list(tapply(dt$dead, dt$pheno_nfs, sum)),
  deaths_harmonized = as.list(tapply(dt_h$dead, dt_h$pheno_nfs, sum)),
  primary = list(
    all_cause = extract_terms(svycoxph(as.formula(paste("Surv(time_m, dead) ~ pheno_nfs +", cov_primary)), design = des_all), "pheno_nfs"),
    fine_gray_cv = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_primary)), design = des_fg_list[["cardiovascular"]]), "pheno_nfs"),
    fine_gray_residual = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_primary)), design = des_fg_list[["residual"]]), "pheno_nfs"),
    fine_gray_cancer = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_primary)), design = des_fg_list[["cancer"]]), "pheno_nfs"),
    fine_gray_diabetes = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_primary)), design = des_fg_list[["diabetes"]]), "pheno_nfs")
  ),
  adjusted_bmi_t2dm = list(
    all_cause = extract_terms(svycoxph(as.formula(paste("Surv(time_m, dead) ~ pheno_nfs +", cov_metab)), design = des_all), "pheno_nfs"),
    fine_gray_cv = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_metab)), design = des_fg_list[["cardiovascular"]]), "pheno_nfs"),
    fine_gray_residual = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_metab)), design = des_fg_list[["residual"]]), "pheno_nfs"),
    fine_gray_cancer = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_metab)), design = des_fg_list[["cancer"]]), "pheno_nfs"),
    fine_gray_diabetes = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ pheno_nfs +", cov_metab)), design = des_fg_list[["diabetes"]]), "pheno_nfs")
  )
)
cat(sprintf("[%.1fs] All sensitivities (incl. NFS symmetric audit & accident negative control) done.\n", proc.time()[3] - t0))

# 6b. Ten-year validation (1999-2008 examinations, administrative censoring at 120 months)
# and one residual model that keeps the collapsed 2015-2016 codes, to show the coding artifact.
d10 <- copy(dt[cycle_start <= 2007])
d10[, time_10 := pmin(time_m, 120)]
d10[, dead_10 := as.integer(dead == 1 & time_m <= 120)]
d10[, cause_10 := fifelse(dead_10 == 1, as.character(cause), "alive")]
des_10 <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~wt, data = d10, nest = TRUE)
f10 <- svycoxph(as.formula(paste("Surv(time_10, dead_10) ~ phenotype +", cov_primary)), design = des_10)
f10m <- svycoxph(as.formula(paste("Surv(time_10, dead_10) ~ phenotype +", cov_metab)), design = des_10)
fg_keep <- paste(c("phenotype", "age_s1", "age_s2", "age_s3", "male", "race4", "smoke", "alc_cat",
                   "viral_num", "cycle_num", "BMXBMI", "t2dm_num", "stratum_uid", "psu_uid", "SEQN"), collapse = " + ")
fg10 <- list()
for (cname in causes) {
  d <- copy(d10)
  d[, ev := factor(fifelse(dead_10 == 0, "censor", fifelse(cause_10 == cname, "target", "compete")),
                   levels = c("censor", "target", "compete"))]
  fg <- finegray(as.formula(paste("Surv(time_10, ev) ~", fg_keep)), data = d, etype = "target", weights = wt, id = SEQN)
  dfg <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~fgwt, data = fg, nest = TRUE)
  fg10[[cname]] <- list(
    primary = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_primary)), design = dfg), "phenotype"),
    metabolic = extract_terms(svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_metab)), design = dfg), "phenotype")
  )
  cat(sprintf("[%.1fs] 10-year Fine-Gray done for %s\n", proc.time()[3] - t0, cname))
}
d10cif <- copy(d10)
d10cif[, time_m := time_10]
d10cif[, dead := dead_10]
d10cif[, cause := cause_10]
d10cif[, mstate := factor(
  fifelse(dead == 0, "censor",
  fifelse(cause == "cardiovascular", "cardiovascular",
  fifelse(cause == "cancer", "cancer",
  fifelse(cause == "residual", "residual",
  fifelse(cause == "diabetes", "diabetes", "other_leading"))))),
  levels = c("censor", "cardiovascular", "cancer", "residual", "diabetes", "other_leading")
)]
R$ten_year <- list(
  n = nrow(d10),
  deaths_within_10y = sum(d10$dead_10),
  deaths_by_cause = as.list(table(d10$cause_10)),
  phenotype_counts = as.list(table(d10$phenotype)),
  phenotype_event_counts = setNames(lapply(levels(d10$phenotype), function(ph) {
    sub <- d10[phenotype == ph]
    list(n = nrow(sub), deaths_all = sum(sub$dead_10),
         deaths_cv = sum(sub$cause_10 == "cardiovascular"),
         deaths_residual = sum(sub$cause_10 == "residual"),
         deaths_cancer = sum(sub$cause_10 == "cancer"),
         deaths_diabetes = sum(sub$cause_10 == "diabetes"))
  }), levels(d10$phenotype)),
  min_followup_months_among_survivors = min(d10$time[d10$dead == 0]),
  all_cause = extract_terms(f10, "phenotype"),
  all_cause_metabolic = extract_terms(f10m, "phenotype"),
  fine_gray = fg10,
  cif = compute_cif_group(d10cif, "phenotype", times_mo = c(60, 120), grid_mo = seq(0, 120, by = 6))
)

d_bad <- copy(dt)
d_bad[, ev := factor(fifelse(dead == 0, "censor", fifelse(cause == "residual", "target", "compete")),
                     levels = c("censor", "target", "compete"))]
fg_bad <- finegray(as.formula(paste("Surv(time_m, ev) ~ phenotype +", cov_primary, "+ stratum_uid + psu_uid + SEQN")),
                   data = d_bad, etype = "target", weights = wt, id = SEQN)
dfg_bad <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~fgwt, data = fg_bad, nest = TRUE)
R$sensitivity$residual_with_2015_collapsed_codes <- extract_terms(
  svycoxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~ phenotype +", cov_primary)), design = dfg_bad),
  "phenotype")
cat(sprintf("[%.1fs] 10-year validation and collapsed-code contrast done.\n", proc.time()[3] - t0))

# 7. Restricted cubic splines for SAFE and FIB-4 vs All-Cause mortality
fit_rcs <- function(score_col, grid_vals, ref_val) {
  qs <- quantile(dt[[score_col]], c(0.01, 0.99), na.rm = TRUE)
  d <- copy(dt)
  d[, sc_clip := pmin(pmax(get(score_col), qs[1]), qs[2])]
  knots <- quantile(d$sc_clip, c(0.10, 0.50, 0.90))
  bknots <- quantile(d$sc_clip, c(0.02, 0.98))
  B <- ns(d$sc_clip, knots = knots, Boundary.knots = bknots)
  for (j in 1:ncol(B)) d[[paste0("sp", j)]] <- B[, j]
  des_sp <- svydesign(ids = ~psu_uid, strata = ~stratum_uid, weights = ~wt, data = d, nest = TRUE)
  f_ac <- svycoxph(as.formula(paste("Surv(time_m, dead) ~ sp1 + sp2 + sp3 + sp4 +", cov_primary)), design = des_sp)
  p_ov <- tryCatch(as.numeric(regTermTest(f_ac, ~ sp1 + sp2 + sp3 + sp4, method = "Wald")$p), error = function(e) NA_real_)
  # Nonlinearity test: compare 4-df spline against linear term
  d[, sc_lin := sc_clip]
  # Fit residual spline terms orthogonal to linear or use Wald on sp2+sp3+sp4 after reparameterizing:
  B_grid <- predict(B, newx = grid_vals)
  B_ref <- as.numeric(predict(B, newx = ref_val))
  diff_mat <- sweep(B_grid, 2, B_ref, "-")
  b_hat <- coef(f_ac)[paste0("sp", 1:4)]
  V_hat <- vcov(f_ac)[paste0("sp", 1:4), paste0("sp", 1:4)]
  lp <- as.numeric(diff_mat %*% b_hat)
  se <- sqrt(rowSums((diff_mat %*% V_hat) * diff_mat))
  list(grid = grid_vals, ref = ref_val, hr = exp(lp), lo = exp(lp - 1.96 * se), hi = exp(lp + 1.96 * se), p_overall = p_ov)
}
R$splines <- list(
  safe_all_cause = fit_rcs("safe", seq(-150, 250, by = 10), 0),
  fib4_all_cause = fit_rcs("fib4", seq(0.3, 4.0, by = 0.1), 1.30)
)

write_json(R, out_json, auto_unbox = TRUE, pretty = TRUE, digits = 6)
cat(sprintf("\n[%.1fs] Saved Module 3 results to %s\n", proc.time()[3] - t0, out_json))

cat("\n=== HEADLINE MODULE 3 RESULTS (Multivariable Survey-Weighted) ===\n")
for (out_nm in c("all_cause", causes)) {
  cat(sprintf("\nOutcome: %s\n", out_nm))
  obj <- if (out_nm == "all_cause") R$models_phenotype$all_cause$multivariable else R$models_phenotype[[out_nm]]$fine_gray_multivariable
  for (ph in names(obj)) {
    x <- obj[[ph]]
    cat(sprintf("  %-22s: %s = %.2f (95%% CI %.2f-%.2f), p=%.3g | E-val(std)=%.2f, E-val(>15%%)=%.2f\n",
                ph, ifelse(out_nm == "all_cause", "HR ", "sHR"), x$hr, x$lo, x$hi, x$p,
                x$evalue_standard$point, x$evalue_common_gt15pct$point))
  }
}
