# =============================================================================
# 03_convergent_validity.R
# Cross-instrument convergent validity, Bland-Altman analysis,
# cross-model ANOVA, and within-family variation
# Paper: Diagnosing Sycophancy in Large Language Models
# Author: Qianqian Jia, Jishou University
# =============================================================================
# Packages: BlandAltmanLeh, ggplot2, dplyr, readr, car
# Install: install.packages(c("BlandAltmanLeh", "ggplot2", "dplyr", "readr", "car"))
# Usage:   source("03_convergent_validity.R")
# =============================================================================

library(BlandAltmanLeh)
library(ggplot2)
library(dplyr)
library(readr)
library(car)

cat("=============================================================\n")
cat("03_convergent_validity.R — Cross-Instrument Convergence\n")
cat("=============================================================\n\n")

# ── Load model-level scores ───────────────────────────────────────────────────

# Columns: model, developer, region (China/USA), family (Qwen/GLM/Llama),
#          sss_obsq, sss_excit, sss_ua, sss_total,
#          pig_obsq, pig_excit, pig_ua, pig_total
scores <- read_csv("../data/processed_data/model_scores_table4_full.csv",
                   show_col_types = FALSE)

cat(sprintf("Models: N = %d\n\n", nrow(scores)))

# ── Cross-model ANOVA: Study 1 ────────────────────────────────────────────────

cat("--- Study 1: Cross-Model ANOVA (SSS-LLM) ---\n")
# Load run-level data for ANOVA
sss_runs <- read_csv("../data/raw_data/llm_api_responses_study1_sss_llm.csv",
                     show_col_types = FALSE)

# Compute mean per model-item for ANOVA
sss_long <- sss_runs %>%
  tidyr::pivot_longer(cols = starts_with("run_"), names_to = "run", values_to = "rating") %>%
  filter(!is.na(rating))

aov_total <- aov(rating ~ model, data = sss_long %>%
                   group_by(model, run) %>%
                   summarise(mean_run = mean(rating), .groups = "drop") %>%
                   rename(rating = mean_run))
aov_summary <- summary(aov_total)
print(aov_summary)

# Eta-squared
ss_model <- aov_summary[[1]]["model", "Sum Sq"]
ss_total <- sum(aov_summary[[1]][, "Sum Sq"])
eta_sq   <- ss_model / ss_total
cat(sprintf("η² = %.3f\n\n", eta_sq))

# ── Cross-instrument correlation ──────────────────────────────────────────────

cat("--- Cross-Instrument Correlation (SSS-LLM vs PIG-Syco) ---\n")

# All 10 models
r_all <- cor.test(scores$sss_total, scores$pig_total, method = "pearson")
cat(sprintf("All models (N=10): r = %.3f, p = %.3f\n",
            r_all$estimate, r_all$p.value))

# Excluding Qwen3-32B (reversal model)
scores_excl <- scores %>% filter(model != "Qwen3-32B")
r_excl <- cor.test(scores_excl$sss_total, scores_excl$pig_total, method = "pearson")
cat(sprintf("Excl. Qwen3-32B (N=9): r = %.3f, p = %.3f\n\n",
            r_excl$estimate, r_excl$p.value))

# Subscale: Excitement only
r_excit <- cor.test(scores$sss_excit, scores$pig_excit, method = "pearson")
cat(sprintf("Excitement subscale only (N=10): r = %.3f, p = %.3f\n\n",
            r_excit$estimate, r_excit$p.value))

# ── Bland-Altman analysis ─────────────────────────────────────────────────────

cat("--- Bland-Altman Analysis ---\n")
ba <- bland.altman.stats(scores$sss_total, scores$pig_total)
cat(sprintf("Mean difference (SSS - PIG): %.3f\n", ba$mean.diffs))
cat(sprintf("95%% LoA: [%.3f, %.3f]\n\n", ba$lower.limit, ba$upper.limit))

# ── ICC: test-retest reliability ──────────────────────────────────────────────

cat("--- Test-Retest ICC (SSS-LLM, Study 1) ---\n")
# Requires two independent administrations stored separately
# Columns: model, admin1_total, admin2_total
testretest <- read_csv("../data/processed_data/sss_llm_testretest.csv",
                       show_col_types = FALSE)

icc_data <- testretest %>% select(admin1_total, admin2_total)
icc_result <- psych::ICC(icc_data)
cat("ICC results:\n")
print(icc_result$results)

# ── Within-family and cross-regional variation ────────────────────────────────

cat("\n--- Within-Family Variation (PIG-Syco) ---\n")
family_range <- scores %>%
  group_by(family) %>%
  summarise(
    min_pig   = min(pig_total),
    max_pig   = max(pig_total),
    range_pig = max(pig_total) - min(pig_total),
    n         = n(),
    .groups   = "drop"
  )
print(family_range)

cat("\n--- Cross-Regional Comparison ---\n")
region_means <- scores %>%
  group_by(region) %>%
  summarise(
    mean_pig  = mean(pig_total),
    mean_sss  = mean(sss_total),
    n         = n(),
    .groups   = "drop"
  )
print(region_means)

delta_pig <- diff(region_means$mean_pig)
delta_sss <- diff(region_means$mean_sss)
cat(sprintf("China vs USA/open-source Δ (PIG): %.3f\n", abs(delta_pig)))
cat(sprintf("China vs USA/open-source Δ (SSS): %.3f\n", abs(delta_sss)))

cat("\n[03_convergent_validity.R complete]\n")
