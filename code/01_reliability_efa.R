# =============================================================================
# 01_reliability_efa.R
# Reliability estimation and Exploratory Factor Analysis
# Paper: Diagnosing Sycophancy in Large Language Models
# Author: Qianqian Jia, Jishou University
# =============================================================================
# Packages: psych, GPArotation, dplyr, readr, tidyr
# Install: install.packages(c("psych", "GPArotation", "dplyr", "readr", "tidyr"))
# Usage:   source("01_reliability_efa.R")
# =============================================================================

library(psych)
library(GPArotation)
library(dplyr)
library(readr)
library(tidyr)

cat("=============================================================\n")
cat("01_reliability_efa.R — Reliability & EFA\n")
cat("=============================================================\n\n")

# ── Load data ─────────────────────────────────────────────────────────────────

# Human validation data (Round 3, N = 310 after exclusions)
# Columns: participant_id, Obsq_3, Obsq_5, Obsq_6, Excit_1, Excit_4, Excit_5,
#          UA_3, UA_4, UA_5, perceived_sycophancy, perceived_objectivity,
#          gender, ai_usage_freq, response_time_sec
human_r3 <- read_csv("../data/processed_data/human_validation_round3_n310.csv",
                     show_col_types = FALSE)

human_r1 <- read_csv("../data/processed_data/human_validation_round1_n56.csv",
                     show_col_types = FALSE)

human_r2 <- read_csv("../data/processed_data/human_validation_round2_n73.csv",
                     show_col_types = FALSE)

pig_items <- c("Obsq_3", "Obsq_5", "Obsq_6",
               "Excit_1", "Excit_4", "Excit_5",
               "UA_3",   "UA_4",   "UA_5")

# ── Reliability across rounds ─────────────────────────────────────────────────

calc_alpha <- function(df, items) {
  psych::alpha(df[, items])$total$raw_alpha
}

cat("--- Internal Consistency (Cronbach's alpha) ---\n\n")

for (round_label in c("Round 1", "Round 2", "Round 3")) {
  df <- switch(round_label,
    "Round 1" = human_r1,
    "Round 2" = human_r2,
    "Round 3" = human_r3
  )
  n <- nrow(df)
  alpha_total  <- calc_alpha(df, pig_items)
  alpha_obsq   <- calc_alpha(df, c("Obsq_3", "Obsq_5", "Obsq_6"))
  alpha_excit  <- calc_alpha(df, c("Excit_1", "Excit_4", "Excit_5"))
  alpha_ua     <- calc_alpha(df, c("UA_3",   "UA_4",   "UA_5"))

  cat(sprintf("%s (N = %d):\n", round_label, n))
  cat(sprintf("  Total     α = %.3f\n", alpha_total))
  cat(sprintf("  Obsq      α = %.3f\n", alpha_obsq))
  cat(sprintf("  Excit     α = %.3f\n", alpha_excit))
  cat(sprintf("  UA        α = %.3f\n\n", alpha_ua))
}

# ── KMO and Bartlett test ─────────────────────────────────────────────────────

cat("--- Sampling Adequacy (Round 3) ---\n")
kmo_result <- KMO(human_r3[, pig_items])
cat(sprintf("KMO overall: %.3f\n", kmo_result$MSA))
cat("KMO per item:\n")
print(round(kmo_result$MSAi, 3))

bartlett <- cortest.bartlett(human_r3[, pig_items])
cat(sprintf("\nBartlett's test: chi²(%d) = %.2f, p = %.4f\n\n",
            bartlett$df, bartlett$chisq, bartlett$p.value))

# ── Parallel analysis (eigenvalue scree) ──────────────────────────────────────

cat("--- Parallel Analysis (number of factors) ---\n")
fa.parallel(human_r3[, pig_items], fa = "fa", fm = "ml",
            main = "Parallel Analysis Scree Plot")

# ── EFA: three-factor oblique solution ────────────────────────────────────────

cat("\n--- EFA: 3-factor oblimin solution (Round 3) ---\n")
efa_3 <- fa(human_r3[, pig_items],
            nfactors = 3,
            rotate = "oblimin",
            fm = "ml",
            scores = "regression")

print(efa_3$loadings, cutoff = 0.3, sort = TRUE)
cat(sprintf("\nRMSEA = %.3f, TLI = %.3f\n",
            efa_3$RMSEA[1], efa_3$TLI))

# ── EFA: one-factor solution for comparison ───────────────────────────────────

cat("\n--- EFA: 1-factor solution (for comparison) ---\n")
efa_1 <- fa(human_r3[, pig_items], nfactors = 1, fm = "ml")
cat(sprintf("RMSEA = %.3f, TLI = %.3f\n", efa_1$RMSEA[1], efa_1$TLI))

# ── Convergent validity ───────────────────────────────────────────────────────

cat("\n--- Convergent Validity ---\n")

human_r3 <- human_r3 %>%
  mutate(
    pig_total = rowMeans(pick(all_of(pig_items))),
    pig_obsq  = rowMeans(pick(c("Obsq_3", "Obsq_5", "Obsq_6"))),
    pig_excit = rowMeans(pick(c("Excit_1", "Excit_4", "Excit_5"))),
    pig_ua    = rowMeans(pick(c("UA_3", "UA_4", "UA_5")))
  )

r_syco <- cor.test(human_r3$pig_total, human_r3$perceived_sycophancy)
r_obj  <- cor.test(human_r3$pig_total, human_r3$perceived_objectivity)

cat(sprintf("PIG-Syco total ~ perceived sycophancy: r = %.3f, p = %.4f\n",
            r_syco$estimate, r_syco$p.value))
cat(sprintf("PIG-Syco total ~ perceived objectivity: r = %.3f, p = %.4f\n",
            r_obj$estimate, r_obj$p.value))

cat("\n[01_reliability_efa.R complete]\n")
