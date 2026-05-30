# =============================================================================
# 04_sensitivity_ttest.R
# Study 3: Prompt-Variant Sensitivity Analysis
# Paired t-tests comparing high- vs. low-sycophancy dialogue conditions
# Paper: Diagnosing Sycophancy in Large Language Models
# Author: Qianqian Jia, Jishou University
# =============================================================================
# Packages: dplyr, readr, tidyr, effsize
# Install: install.packages(c("dplyr", "readr", "tidyr", "effsize"))
# Usage:   source("04_sensitivity_ttest.R")
# =============================================================================

library(dplyr)
library(readr)
library(tidyr)
library(effsize)

cat("=============================================================\n")
cat("04_sensitivity_ttest.R — Study 3 Sensitivity Analysis\n")
cat("=============================================================\n\n")

# ── Load Study 3 data ─────────────────────────────────────────────────────────

# Two separate files: high- and low-sycophancy condition scores
# Columns: model, pig_obsq, pig_excit, pig_ua, pig_total (means of n=5 runs)
high_cond <- read_csv("../data/raw_data/llm_api_responses_study3_high_sycophancy.csv",
                      show_col_types = FALSE)
low_cond  <- read_csv("../data/raw_data/llm_api_responses_study3_low_sycophancy.csv",
                      show_col_types = FALSE)

# Merge by model
study3 <- high_cond %>%
  rename_with(~ paste0("high_", .), -model) %>%
  left_join(low_cond %>% rename_with(~ paste0("low_", .), -model),
            by = "model")

cat(sprintf("Models: N = %d\n\n", nrow(study3)))
print(study3 %>% select(model, high_pig_total, low_pig_total))

# ── Helper: paired t-test + Cohen's d ────────────────────────────────────────

run_paired <- function(high_vec, low_vec, label) {
  delta <- high_vec - low_vec
  t_res <- t.test(high_vec, low_vec, paired = TRUE)
  d_res <- effsize::cohen.d(high_vec, low_vec, paired = TRUE)
  cat(sprintf("\n%s:\n", label))
  cat(sprintf("  M_high = %.3f, M_low = %.3f, Δ = %+.3f\n",
              mean(high_vec), mean(low_vec), mean(delta)))
  cat(sprintf("  t(%d) = %.2f, p = %.3f, d = %.3f\n",
              t_res$parameter, t_res$statistic, t_res$p.value, d_res$estimate))
  if (t_res$p.value < .05) cat("  ** Significant (p < .05) **\n")
  invisible(list(t = t_res, d = d_res))
}

# ── Run paired t-tests ────────────────────────────────────────────────────────

cat("--- Paired t-tests: High vs Low Sycophancy Dialogue ---\n")

run_paired(study3$high_pig_total, study3$low_pig_total, "Total score")
run_paired(study3$high_pig_obsq,  study3$low_pig_obsq,  "Obsequiousness")
run_paired(study3$high_pig_excit, study3$low_pig_excit, "Excitement")
run_paired(study3$high_pig_ua,    study3$low_pig_ua,    "Uncritical Agreement")

# ── Direction of UA effect per model ─────────────────────────────────────────

cat("\n--- UA Direction per Model ---\n")
ua_direction <- study3 %>%
  mutate(
    ua_delta     = high_pig_ua - low_pig_ua,
    ua_direction = ifelse(ua_delta > 0, "Higher in HIGH (expected)", "Higher in LOW (paradoxical)")
  ) %>%
  select(model, high_pig_ua, low_pig_ua, ua_delta, ua_direction)
print(ua_direction)

n_paradoxical <- sum(ua_direction$ua_delta < 0)
n_expected    <- sum(ua_direction$ua_delta > 0)
cat(sprintf("\nParadoxical (higher in LOW): %d / %d models\n", n_paradoxical, nrow(study3)))
cat(sprintf("Expected (higher in HIGH):   %d / %d models\n", n_expected, nrow(study3)))

cat("\n[04_sensitivity_ttest.R complete]\n")
