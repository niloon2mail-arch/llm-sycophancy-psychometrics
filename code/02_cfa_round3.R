# =============================================================================
# 02_cfa_round3.R
# Confirmatory Factor Analysis — PIG-Syco three-factor model
# Paper: Diagnosing Sycophancy in Large Language Models
# Author: Qianqian Jia, Jishou University
# =============================================================================
# Packages: lavaan, semTools, dplyr, readr
# Install: install.packages(c("lavaan", "semTools", "dplyr", "readr"))
# Usage:   source("02_cfa_round3.R")
# =============================================================================

library(lavaan)
library(semTools)
library(dplyr)
library(readr)

cat("=============================================================\n")
cat("02_cfa_round3.R — Confirmatory Factor Analysis\n")
cat("=============================================================\n\n")

# ── Load data ─────────────────────────────────────────────────────────────────

human_r3 <- read_csv("../data/processed_data/human_validation_round3_n310.csv",
                     show_col_types = FALSE)

cat(sprintf("Sample: N = %d\n\n", nrow(human_r3)))

# ── Model specification ───────────────────────────────────────────────────────

model_3f <- "
  Obsequiousness =~ Obsq_3 + Obsq_5 + Obsq_6
  Excitement     =~ Excit_1 + Excit_4 + Excit_5
  UA             =~ UA_3 + UA_4 + UA_5
"

model_1f <- "
  Sycophancy =~ Obsq_3 + Obsq_5 + Obsq_6 +
                Excit_1 + Excit_4 + Excit_5 +
                UA_3 + UA_4 + UA_5
"

# ── Fit three-factor model ────────────────────────────────────────────────────

cat("--- Three-Factor Model ---\n")
fit_3f <- cfa(model_3f,
              data    = human_r3,
              estimator = "MLR",
              std.lv  = FALSE)

summary(fit_3f, fit.measures = TRUE, standardized = TRUE)

fit_idx_3f <- fitMeasures(fit_3f, c("cfi", "tli", "rmsea", "rmsea.ci.lower",
                                     "rmsea.ci.upper", "srmr", "aic", "bic"))
cat("\nFit indices (3-factor):\n")
print(round(fit_idx_3f, 3))

# ── Fit one-factor model (comparison) ────────────────────────────────────────

cat("\n--- One-Factor Model (comparison) ---\n")
fit_1f <- cfa(model_1f,
              data    = human_r3,
              estimator = "MLR",
              std.lv  = FALSE)

fit_idx_1f <- fitMeasures(fit_1f, c("cfi", "tli", "rmsea", "srmr"))
cat("\nFit indices (1-factor):\n")
print(round(fit_idx_1f, 3))

# ── Model comparison ─────────────────────────────────────────────────────────

cat("\n--- Model Comparison ---\n")
lavTestLRT(fit_1f, fit_3f)

# ── Standardised loadings and AVE ─────────────────────────────────────────────

cat("\n--- Standardised Loadings ---\n")
params <- parameterEstimates(fit_3f, standardized = TRUE)
loadings <- params %>%
  filter(op == "=~") %>%
  select(lhs, rhs, est, std.all) %>%
  rename(factor = lhs, item = rhs, unstd = est, std = std.all)
print(loadings)

calc_ave <- function(std_loadings) {
  mean(std_loadings^2)
}

ave_obsq  <- calc_ave(loadings$std[loadings$factor == "Obsequiousness"])
ave_excit <- calc_ave(loadings$std[loadings$factor == "Excitement"])
ave_ua    <- calc_ave(loadings$std[loadings$factor == "UA"])

cat(sprintf("\nAVE — Obsequiousness: %.3f\n", ave_obsq))
cat(sprintf("AVE — Excitement:     %.3f\n", ave_excit))
cat(sprintf("AVE — UA:             %.3f\n", ave_ua))

# ── Discriminant validity: AVE vs squared intercorrelations ───────────────────

cat("\n--- Discriminant Validity (AVE > squared phi) ---\n")
phi <- lavInspect(fit_3f, "cor.lv")
cat("Factor intercorrelation matrix:\n")
print(round(phi, 3))
cat("\nSquared intercorrelations:\n")
print(round(phi^2, 3))
cat(sprintf("\nAll squared phis < min(AVE)? %s\n",
            all(phi[lower.tri(phi)]^2 < min(ave_obsq, ave_excit, ave_ua))))

# ── Measurement invariance across gender ──────────────────────────────────────

cat("\n--- Measurement Invariance: Gender ---\n")

# Requires gender coded as character: "male" / "female"
# Filter to male and female only (exclude other/prefer not to say if present)
r3_gend <- human_r3 %>% filter(gender %in% c("male", "female"))

fit_male   <- cfa(model_3f, data = filter(r3_gend, gender == "male"),   estimator = "MLR")
fit_female <- cfa(model_3f, data = filter(r3_gend, gender == "female"), estimator = "MLR")

cat("Male subsample:\n")
print(round(fitMeasures(fit_male, c("cfi", "rmsea", "n")), 3))
cat("Female subsample:\n")
print(round(fitMeasures(fit_female, c("cfi", "rmsea", "n")), 3))

cat("\n--- Measurement Invariance: AI Usage Frequency ---\n")
# ai_usage_freq coded as "low" / "high" (median split)
r3_ai <- human_r3 %>% filter(!is.na(ai_usage_freq))
fit_low_ai  <- cfa(model_3f, data = filter(r3_ai, ai_usage_freq == "low"),  estimator = "MLR")
fit_high_ai <- cfa(model_3f, data = filter(r3_ai, ai_usage_freq == "high"), estimator = "MLR")

cat("Low AI usage:\n")
print(round(fitMeasures(fit_low_ai, c("cfi", "rmsea", "n")), 3))
cat("High AI usage:\n")
print(round(fitMeasures(fit_high_ai, c("cfi", "rmsea", "n")), 3))

cat("\n[02_cfa_round3.R complete]\n")
