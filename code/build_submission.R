## ---------------------------------------------------------------------------
## build_submission.R -- converts a run_*.csv from pilot_pipeline.py's own
## internal schema into the EXACT Tier 1 submission format submission_spec.R
## validates against (column renaming, column dropping, required filename
## pattern). Mirrors build_submission_file() in pilot_pipeline.py exactly --
## see that Python version's docstring for the full rationale.
##
## Does NOT re-run check.R for you -- always run the real
## check_submission()/check_repo() from this template against the output
## before depositing; this only builds a well-formed candidate, it doesn't
## independently re-verify every rule the way check.R itself does.
##
## Usage:
##   source("build_submission.R")
##   build_submission(
##     source_path = "run_target_llama33_70b_bf16.csv",
##     team_id     = "team_28",
##     entry       = "primary",     # or "secondary-1", "secondary-2"
##     version     = 1,
##     output_dir  = "predictions"
##   )
## ---------------------------------------------------------------------------

## No tidyverse dependency -- the logic below is base R throughout (see
## chat, Aug 2026: dplyr::rename(any_of(...)) had a real, verified direction
## bug, switched to base R renaming/read/write instead, which was directly
## tested end-to-end and is also one less dependency for anyone running
## this outside the full submission-template environment).

## Raw pipeline column -> official submission-template column name, from
## codebook.csv, verified against the real submission-template repo (Aug
## 2026), not guessed.
submission_column_rename <- c(
  trust_competent_1   = "trust_competence_1",
  trust_intelligent_1 = "trust_competence_2",
  trust_qualified_1   = "trust_competence_3",
  trust_honest_1      = "trust_integrity_1",
  trust_ethical_1     = "trust_integrity_2",
  trust_sincere_1     = "trust_integrity_3",
  trust_concerned_1   = "trust_benevolence_1",
  trust_improve_1     = "trust_benevolence_2",
  trust_considerate_1 = "trust_benevolence_3",
  trust_feedback_1    = "trust_openness_1",
  trust_transparent_1 = "trust_openness_2",
  trust_attention_1   = "trust_openness_3",
  trust_post_1        = "trust_post",
  distrust_1          = "distrust_post",
  belief_post_1       = "belief_post",
  policy_general_1    = "policy_general",
  donation            = "donation_ams"
)

## The full, exact 33-column Tier 1 schema, in the same order as the real
## example file -- confirmed by reading predictions/example_T1_primary_v1.csv
## and scripts/lib/submission_spec.R's tier1_required list directly. Only
## trust_multidimensional's 12 sub-items are kept individually; every other
## multi-item scale (policy_role, inst_trust, concern, policy_specific,
## behavior) keeps ONLY its _mean column, not its raw items.
submission_tier1_columns <- c(
  "profile_id", "condition", "gender", "age_band", "race", "education", "income", "party",
  "trust_multidimensional",
  "trust_competence_1", "trust_competence_2", "trust_competence_3",
  "trust_integrity_1", "trust_integrity_2", "trust_integrity_3",
  "trust_benevolence_1", "trust_benevolence_2", "trust_benevolence_3",
  "trust_openness_1", "trust_openness_2", "trust_openness_3",
  "trust_post", "distrust_post", "funding_perceptions",
  "policy_role_mean", "inst_trust_mean",
  "belief_post", "concern_mean", "policy_general",
  "policy_specific_mean", "behavior_mean",
  "donation_ams", "newsletter_signup"
)

build_submission <- function(source_path, team_id, entry, version = 1, output_dir = ".") {

  if (!grepl("^(primary|secondary-\\d+)$", entry)) {
    stop(sprintf("entry must be 'primary' or 'secondary-N', got '%s'", entry))
  }

  d <- read.csv(source_path, stringsAsFactors = FALSE)

  # Drop any column not in the known legitimate set BEFORE renaming -- a
  # real, confirmed risk otherwise: a rare stray artifact column (e.g.
  # Qwen occasionally emitting an unrequested "trust_openness_1" field, a
  # leftover from an item-order-confusion issue found earlier) can
  # collide with a RENAME DESTINATION name (trust_feedback_1 -> also
  # "trust_openness_1"), producing two columns under one name. R's
  # d[, "name"] selection on a duplicate-named column silently returns
  # only the FIRST (leftmost) match, not both -- verified this happened
  # to pick the correct, fully-populated column rather than the stray one
  # in a real test (see chat, Aug 2026), but ONLY because the canonical
  # column happened to sit earlier in the file than the stray one. That's
  # an accident of column order, not a guarantee -- a future run where a
  # stray artifact lands earlier would silently substitute near-empty
  # noise for real data with no visible error. Dropping unrecognized
  # columns up front makes the collision structurally impossible
  # regardless of ordering or what a future stray artifact is named.
  legitimate_source_columns <- union(
    names(submission_column_rename),
    setdiff(submission_tier1_columns, submission_column_rename)
  )
  stray <- setdiff(names(d), legitimate_source_columns)
  if (length(stray) > 0) {
    cat(sprintf("Dropping %d unrecognized column(s) before renaming (stray artifacts, not part of the canonical schema): %s\n",
                length(stray), paste(stray, collapse = ", ")))
    d <- d[, !(names(d) %in% stray), drop = FALSE]
  }

  # Base R renaming, not dplyr::rename(any_of(...)) -- that combination
  # expects the vector as c(new_name = "old_name"), the OPPOSITE direction
  # from submission_column_rename's c(old_name = "new_name") above, and
  # silently renamed nothing when tried that way (see chat, Aug 2026: a
  # real bug, caught by actually running it, not a hypothetical). This
  # base R loop is unambiguous about direction and was directly verified
  # against the real data before being trusted here.
  for (old in names(submission_column_rename)) {
    if (old %in% names(d)) names(d)[names(d) == old] <- submission_column_rename[[old]]
  }

  missing <- setdiff(submission_tier1_columns, names(d))
  if (length(missing) > 0) {
    stop(sprintf(
      "Source file is missing columns needed for the submission format: %s -- check it went through build_derived_columns() correctly.",
      paste(missing, collapse = ", ")
    ))
  }

  d <- d[, submission_tier1_columns]
  ## newsletter_signup must be a clean 0/1 -- guard against a stray float
  ## artifact (e.g. 0.9999999) that would fail check.R's string-match
  ## against {"0","1","TRUE","FALSE"} even though it's "basically" 0 or 1.
  d$newsletter_signup <- as.integer(round(d$newsletter_signup))

  if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)
  filename <- sprintf("%s_T1_%s_v%d.csv", team_id, entry, version)
  out_path <- file.path(output_dir, filename)
  write.csv(d, out_path, row.names = FALSE)

  cat(sprintf("Built: %s (%d rows, %d columns)\n", out_path, nrow(d), ncol(d)))
  cat("Run the real check_submission()/check_repo() against this before depositing --\n")
  cat("this only builds a well-formed candidate, it doesn't independently replicate\n")
  cat("every check.R rule.\n")
  invisible(out_path)
}
