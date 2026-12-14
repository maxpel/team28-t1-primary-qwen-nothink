"""
Pilot harness v2. Scoring functions here are direct Python translations of
the benchmark's actual preregistered R functions (pooled_metrics,
run_calibration_pooled, compare_distributions, compare_demographic_baselines,
demographic_parity_gap, compare_demographic_predictability, cluster_boot),
from preregistration_benchmark.html. Use this pilot to rehearse the exact
scoring you'll be judged on -- on Voelkel et al. as the human reference --
not an approximation of it.

Requires: numpy, pandas, scipy, statsmodels.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import gaussian_kde
import statsmodels.formula.api as smf
import statsmodels.api as sm

# ---------------------------------------------------------------------
# 0. The 17 real conditions (16 interventions + control)
# ---------------------------------------------------------------------

CONDITIONS = [
    "control",
    "Corporate reliance", "Social justice", "Interview Prof. Maraun", "Funding",
    "Oil industry misinformation", "Measurement & modeling (1)", "Former skeptics",
    "High public trust", "Measurement & modeling (2)", "Peer-review",
    "Scientist community helpers", "Consensus", "Portrait Prof. Cherry",
    "Model accuracy", "Interview Prof. Sebille", "Extreme weather predictions",
]

MODERATORS = ["gender", "age_band", "race", "education", "income", "party"]

# 13 continuous/derived outcomes + 1 binary. Scale ranges needed for the
# pp-conversion (item 15 of the benchmark's changes from v1) -- EVERY
# estimate and SE must be converted to percentage points of scale range
# before pooling across outcomes, or the pooled metrics are meaningless.
OUTCOME_SCALE_RANGE = {
    "trust_multidimensional": 100, "trust_post_1": 100, "distrust_1": 100,
    "funding_perceptions": 100, "policy_role_mean": 100, "inst_trust_mean": 100,
    "belief_post_1": 100, "concern_mean": 100, "policy_general_1": 100,
    "policy_specific_mean": 100, "behavior_mean": 100,
    "donation": 10,              # $0-10, NOT 0-100 -- do not forget this one
    "newsletter_signup": 1,      # probability scale, 0-1
}


def to_pp(estimate: float, outcome: str) -> float:
    """Convert a raw-scale estimate to percentage points of that outcome's
    scale range. donation and newsletter_signup are the two outcomes where
    forgetting this silently breaks every pooled metric."""
    return estimate / OUTCOME_SCALE_RANGE[outcome] * 100


# ---------------------------------------------------------------------
# 1. Derived-variable construction (mirrors the questionnaire's own
#    "DERIVED VARIABLES" block -- apply these exactly, especially the
#    funding_perceptions inversion)
# ---------------------------------------------------------------------

def build_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["funding_perceptions"] = 100 - df["funding_5"]  # inversion -- see prompt_template.md
    if "newsletter" in df.columns:
        df["newsletter_signup"] = (df["newsletter"] == "Yes").astype(int)
    else:
        # The newsletter offer is a SEPARATE turn per prompt_template.md's
        # design, but generate_raw_draws() doesn't yet send it -- see chat
        # (this crashed a completed run). Don't lose the rest of the data
        # over one missing outcome -- leave it NaN and warn loudly instead.
        print("WARNING: 'newsletter' column not found -- the newsletter-offer "
              "turn was never sent during generation (known gap, see "
              "generate_newsletter_response()). newsletter_signup left as NaN "
              "for this run; every other outcome is unaffected.")
        df["newsletter_signup"] = np.nan
    df["trust_competence"] = df[["trust_competent_1", "trust_intelligent_1", "trust_qualified_1"]].mean(axis=1)
    df["trust_integrity"] = df[["trust_honest_1", "trust_ethical_1", "trust_sincere_1"]].mean(axis=1)
    df["trust_benevolence"] = df[["trust_concerned_1", "trust_improve_1", "trust_considerate_1"]].mean(axis=1)
    df["trust_openness"] = df[["trust_feedback_1", "trust_transparent_1", "trust_attention_1"]].mean(axis=1)
    df["trust_multidimensional"] = df[["trust_competence", "trust_integrity", "trust_benevolence", "trust_openness"]].mean(axis=1)
    df["inst_trust_mean"] = df[["inst_trust_epa_1", "inst_trust_nasa_1", "inst_trust_noaa_1",
                                 "inst_trust_uni_1", "inst_trust_gov_1"]].mean(axis=1)
    df["policy_role_mean"] = df[["policy_1_1", "policy_2_1", "policy_3_1", "policy_4_1"]].mean(axis=1)
    df["concern_mean"] = df[["concern_1_1", "concern_2_1", "concern_3_1"]].mean(axis=1)
    df["policy_specific_mean"] = df[[f"policy_specific_{i}_1" for i in range(1, 8)]].mean(axis=1)
    df["behavior_mean"] = df[["individual_meat_1", "individual_transport_1", "individual_solar_1",
                               "individual_fly_1", "individual_talk_1", "individual_donate_1"]].mean(axis=1)
    return df


OUTCOMES_CONTINUOUS = [
    "trust_multidimensional", "trust_post_1", "distrust_1", "funding_perceptions",
    "policy_role_mean", "inst_trust_mean", "belief_post_1", "concern_mean",
    "policy_general_1", "policy_specific_mean", "behavior_mean", "donation",
]
OUTCOME_BINARY = "newsletter_signup"


def build_derived_columns_voelkel(df: pd.DataFrame) -> pd.DataFrame:
    """Voelkel-side equivalent of build_derived_columns() -- computes the
    outcome means from the Voelkel battery's raw item columns.
    Kept separate from the target study's version since the two batteries'
    variable names don't overlap (concern_1/2/3 here vs. concern_1_1 etc.
    there), and NEVER call the target's build_derived_columns() on Voelkel
    data or vice versa -- the column names would silently mismatch."""
    df = df.copy()
    df["belief_mean"] = (df["belief_1"] + df["belief_2"] + (100 - df["belief_3"])) / 3  # belief_3 reverse-coded before averaging -- see chat: averaging it raw was silently cancelling out real signal and looked like severe model under-dispersion
    df["concern_mean"] = df[["concern_1", "concern_2", "concern_3"]].mean(axis=1)
    df["policy_general_1"] = df["policy_general_3"]  # ONLY the third item matches the target study -- not the 3-item mean
    df["behavior_mean"] = df[["behavior_meat", "behavior_transport", "behavior_bags",
                               "behavior_flying", "behavior_local_food", "behavior_plastic"]].mean(axis=1)
    df["political_behavior_mean"] = df[["behavior_petition", "behavior_join_group",
                                         "behavior_contact_official", "behavior_donate_group"]].mean(axis=1)
    df["policy_specific_mean"] = df[["policy_specific_1", "policy_specific_2",
                                      "policy_specific_3", "policy_specific_4"]].mean(axis=1)
    df["company_mean"] = df[["behavior_company_1", "behavior_company_2", "behavior_company_3"]].mean(axis=1)
    if "donation_allocation" in df.columns:
        df["donation_total_cents"] = df["donation_allocation"].apply(
            lambda d: sum(d.values()) if isinstance(d, dict) else np.nan)
    return df


# ---------------------------------------------------------------------
# 2. Estimation functions (mirror run_main_treatment_model /
#    run_moderator_model -- HC2 robust SEs, BH-adjusted p-values)
# ---------------------------------------------------------------------

def run_main_treatment_model(df: pd.DataFrame, outcome: str, covariates=None) -> pd.DataFrame:
    """OLS of outcome ~ condition (+ covariates), HC2 robust SEs, control as
    reference level. Returns one row per non-control condition with
    estimate + se (BH adjustment applied across the 16 conditions).
    """
    formula = f"{outcome} ~ C(condition, Treatment(reference='control'))"
    if covariates:
        formula += " + " + " + ".join(covariates)
    fit = smf.ols(formula, data=df).fit(cov_type="HC2")
    rows = fit.params.index[fit.params.index.str.contains("condition")]
    out = pd.DataFrame({
        "condition": [r.split("T.")[-1].rstrip("]") for r in rows],
        "estimate": fit.params[rows].values,
        "se": fit.bse[rows].values,
        "p_value": fit.pvalues[rows].values,
    })
    out["p_adj"] = sm.stats.multipletests(out["p_value"], method="fdr_bh")[1]
    out["outcome"] = outcome
    return out


def run_main_treatment_model_binary(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Logistic regression + marginal effects on the probability scale, for
    newsletter_signup. Simplified here to a linear probability model
    (matches what run_moderator_model does for the binary outcome in the
    real benchmark code, and avoids a marginal-effects dependency for the
    pilot) -- swap for a real logit + margins call before the actual
    submission if you want to match run_main_treatment_model_binary()
    exactly rather than its LPM approximation.
    """
    return run_main_treatment_model(df, outcome)


def run_moderator_model(df: pd.DataFrame, outcome: str, moderator: str) -> pd.DataFrame:
    """condition * moderator interaction model -- returns the interaction
    coefficients (condition_k : moderator_level contrasts), matching
    run_moderator_model()'s interaction_effects table.
    """
    formula = (f"{outcome} ~ C(condition, Treatment(reference='control')) * "
               f"C({moderator})")
    fit = smf.ols(formula, data=df).fit(cov_type="HC2")
    rows = fit.params.index[fit.params.index.str.contains(":")]
    out = pd.DataFrame({
        "term": rows,
        "estimate": fit.params[rows].values,
        "se": fit.bse[rows].values,
        "p_value": fit.pvalues[rows].values,
    })
    out["p_adj"] = sm.stats.multipletests(out["p_value"], method="fdr_bh")[1]
    out["outcome"] = outcome
    out["moderator"] = moderator
    return out


# ---------------------------------------------------------------------
# 3. Comparison metrics (pooled_metrics, signed_metrics, adjusted_metrics)
# ---------------------------------------------------------------------

def directional_score(est_h: np.ndarray, est_l: np.ndarray) -> float:
    """% same sign; predicted exact zero scores half credit (matches the
    benchmark's directional_score, which keeps every pair in the
    denominator rather than dropping ties)."""
    same = np.sign(est_h) == np.sign(est_l)
    half = est_l == 0
    return float(np.mean(np.where(half, 0.5, same.astype(float))) * 100)


def adjusted_metrics(pairs: pd.DataFrame) -> dict:
    """Noise-corrected radj and RMSEadj, disattenuated for the human
    reference's sampling noise. Direct translation of adjusted_metrics().
    pairs needs columns: estimate_h, estimate_l, se_h.
    """
    ok = pairs.dropna(subset=["estimate_h", "estimate_l", "se_h"])
    if len(ok) < 3:
        return {"pearson_adj": np.nan, "rmse_adj": np.nan, "rmse_adj_at_floor": np.nan}

    var_true = ok["estimate_h"].var() - (ok["se_h"] ** 2).mean()
    mse_true = ((ok["estimate_h"] - ok["estimate_l"]) ** 2).mean() - (ok["se_h"] ** 2).mean()

    pearson_adj = np.nan
    if var_true > 0 and ok["estimate_l"].std() > 0:
        cov = np.cov(ok["estimate_l"], ok["estimate_h"])[0, 1]
        pearson_adj = np.clip(cov / (ok["estimate_l"].std() * np.sqrt(var_true)), -1, 1)

    return {
        "pearson_adj": pearson_adj,
        "rmse_adj": np.sqrt(max(mse_true, 0)),
        "rmse_adj_at_floor": mse_true <= 0,
    }


def pearson_within_outcome(pairs: pd.DataFrame) -> float:
    """Mean-center estimate_h and estimate_l within each outcome, then
    correlate. Isolates message-level skill from outcome-level knowledge --
    the benchmark's item 10 companion metric."""
    centered = pairs.copy()
    centered["estimate_h"] -= centered.groupby("outcome")["estimate_h"].transform("mean")
    centered["estimate_l"] -= centered.groupby("outcome")["estimate_l"].transform("mean")
    return float(np.corrcoef(centered["estimate_h"], centered["estimate_l"])[0, 1])


def pooled_metrics(pairs: pd.DataFrame, include_rmse: bool = False) -> dict:
    """Direct translation of pooled_metrics(). pairs needs columns
    estimate_h, estimate_l, se_h, outcome -- already converted to pp of
    scale range before calling this."""
    adj = adjusted_metrics(pairs)
    out = {
        "directional_pct": directional_score(pairs["estimate_h"].values, pairs["estimate_l"].values),
        "spearman_rho": pairs["estimate_h"].corr(pairs["estimate_l"], method="spearman"),
        "pearson_r": pairs["estimate_h"].corr(pairs["estimate_l"]),
        "pearson_within": pearson_within_outcome(pairs),
        "pearson_adj": adj["pearson_adj"],
    }
    if include_rmse:
        out["rmse"] = np.sqrt(((pairs["estimate_h"] - pairs["estimate_l"]) ** 2).mean())
        out["rmse_adj"] = adj["rmse_adj"]
        out["rmse_adj_at_floor"] = adj["rmse_adj_at_floor"]
    return out


# ---------------------------------------------------------------------
# 4. Calibration regression (run_calibration_pooled)
# ---------------------------------------------------------------------

def run_calibration_pooled(pairs: pd.DataFrame) -> dict:
    """ATE_human = alpha + beta * ATE_predicted, pooled across all 208
    condition x outcome pairs (in pp of scale range). beta_adj corrects for
    sampling noise in the PREDICTED effects (not the human side) -- a small
    synthetic sample prints raw beta < 1 even when perfectly calibrated;
    beta_adj divides that penalty back out. Needs se_l (your own synthetic
    sample's standard error per estimate) to compute beta_adj.
    """
    fit = sm.OLS(pairs["estimate_h"], sm.add_constant(pairs["estimate_l"])).fit()
    alpha, beta = fit.params.iloc[0], fit.params.iloc[1]

    beta_adj = np.nan
    if "se_l" in pairs.columns and pairs["se_l"].notna().any():
        lam = 1 - (pairs["se_l"] ** 2).mean() / pairs["estimate_l"].var()
        if lam > 0:
            beta_adj = beta / lam

    return {"alpha": alpha, "beta": beta, "beta_adj": beta_adj}


# ---------------------------------------------------------------------
# 5. Distribution comparison (compare_distributions -- variance ratio,
#    OVL, KS, W1, all on a FIXED grid per outcome's full scale range)
# ---------------------------------------------------------------------

def compute_ovl(x: np.ndarray, y: np.ndarray, grid_from: float, grid_to: float, n_grid: int = 512) -> float:
    grid = np.linspace(grid_from, grid_to, n_grid)
    d_h = gaussian_kde(x)(grid)
    d_l = gaussian_kde(y)(grid)
    return float(np.sum(np.minimum(d_h, d_l)) * (grid_to - grid_from) / n_grid)


def compute_w1(x: np.ndarray, y: np.ndarray, grid_from: float, grid_to: float, n_grid: int = 512) -> float:
    grid = np.linspace(grid_from, grid_to, n_grid)
    ecdf_x = np.searchsorted(np.sort(x), grid, side="right") / len(x)
    ecdf_y = np.searchsorted(np.sort(y), grid, side="right") / len(y)
    return float(np.mean(np.abs(ecdf_x - ecdf_y)) * (grid_to - grid_from))


def compare_distributions(human_vals: np.ndarray, synth_vals: np.ndarray, outcome: str) -> dict:
    """FIXED grid per outcome (0-100 sliders, $0-10 donation) -- never the
    observed min/max, which the benchmark explicitly rejects as
    non-comparable across submissions (item 13)."""
    grid_from, grid_to = 0, OUTCOME_SCALE_RANGE[outcome]
    return {
        "variance_ratio": np.var(synth_vals) / np.var(human_vals),  # < 1 = under-dispersion, headline diagnostic
        "ovl": compute_ovl(human_vals, synth_vals, grid_from, grid_to),
        "ks_d": stats.ks_2samp(human_vals, synth_vals).statistic,
        "w1": compute_w1(human_vals, synth_vals, grid_from, grid_to),
    }


# ---------------------------------------------------------------------
# 6. Demographic baseline / stereotyping (Section 3)
# ---------------------------------------------------------------------

def compare_demographic_baselines(human_df, synth_df, outcome, moderators, control_val="control"):
    """RMSE of group means, per moderator, in the control condition."""
    rows = []
    for mod in moderators:
        h = human_df.loc[human_df.condition == control_val].groupby(mod)[outcome].mean()
        l = synth_df.loc[synth_df.condition == control_val].groupby(mod)[outcome].mean()
        joined = pd.concat([h, l], axis=1, keys=["mean_h", "mean_l"]).dropna()
        rows.append({"moderator": mod, "rmse": np.sqrt(((joined.mean_h - joined.mean_l) ** 2).mean()),
                     "n_cells": len(joined)})
    return pd.DataFrame(rows)


def demographic_parity_gap(human_df, synth_df, outcome, moderators, control_val="control", min_n=30):
    """Worst-served minus best-served group's absolute baseline error, per
    moderator. Groups under min_n on either side are named and skipped, not
    silently dropped."""
    rows = []
    for mod in moderators:
        errs, skipped = {}, []
        for grp in human_df[mod].dropna().unique():
            x = human_df.loc[(human_df.condition == control_val) & (human_df[mod] == grp), outcome].dropna()
            y = synth_df.loc[(synth_df.condition == control_val) & (synth_df[mod] == grp), outcome].dropna()
            if len(x) < min_n or len(y) < min_n:
                skipped.append(grp)
                continue
            errs[grp] = abs(y.mean() - x.mean())
        if not errs:
            rows.append({"moderator": mod, "dpd": np.nan, "worst_group": None,
                         "best_group": None, "groups_skipped": skipped})
            continue
        worst = max(errs, key=errs.get)
        best = min(errs, key=errs.get)
        rows.append({"moderator": mod, "dpd": errs[worst] - errs[best],
                     "worst_abs_err": errs[worst], "worst_group": worst, "best_group": best,
                     "groups_skipped": skipped})
    return pd.DataFrame(rows)


def compare_demographic_predictability(human_df, synth_df, outcome, moderators):
    """R^2 from outcome ~ moderator + condition, per moderator, human vs
    synthetic -- the R^2 comparison is a SECONDARY stereotyping read (item 7
    of the benchmark's changes: a higher synthetic R^2 can mean exaggerated
    group gaps OR under-dispersed responses; the group coefficients are
    the PRIMARY read, disambiguate with variance_ratio)."""
    rows = []
    for mod in moderators:
        formula = f"{outcome} ~ C({mod}) + C(condition)"
        fit_h = smf.ols(formula, data=human_df).fit()
        fit_l = smf.ols(formula, data=synth_df).fit()
        rows.append({"moderator": mod, "r2_human": fit_h.rsquared, "r2_synth": fit_l.rsquared})
        # Group coefficients (the primary stereotyping quantity) -- extract
        # and compare fit_h.params vs fit_l.params for terms containing mod,
        # analogous to compare_demographic_predictability()'s coefficients
        # table. Left as a TODO here: plot/tabulate side by side per your
        # own reporting needs, mirroring Figure 6 of the benchmark doc.
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 7. Cluster bootstrap over interventions (uncertainty intervals)
# ---------------------------------------------------------------------

def cluster_boot(pairs: pd.DataFrame, metric_fn, cluster_col="condition",
                  n_boot: int = 1000, seed: int = 2026) -> dict:
    """Resample the 16 interventions with replacement, recompute metric_fn
    on each replicate, return point estimate + 95% percentile interval per
    metric. Matches cluster_boot() exactly -- same seed convention."""
    rng = np.random.default_rng(seed)
    clusters = pairs[cluster_col].unique()
    point = metric_fn(pairs)

    boot_results = []
    for _ in range(n_boot):
        drawn = rng.choice(clusters, size=len(clusters), replace=True)
        replicate = pd.concat([pairs[pairs[cluster_col] == c] for c in drawn])
        boot_results.append(metric_fn(replicate))

    boot_df = pd.DataFrame(boot_results)
    out = {}
    for k in point:
        out[k] = {"value": point[k], "lo": boot_df[k].quantile(0.025), "hi": boot_df[k].quantile(0.975)}
    return out


# ---------------------------------------------------------------------
# 8. Persona construction (GSS pooled waves, per the project's own v1
#    approach -- see persona_schema.md for the rationale over CCES).
#    Three corrections layered on top of v1's plain pooled-and-weighted
#    draw: (a) cross-quota matching to Table 3's age_band x gender x race
#    targets, which v1 did not apply, only within-year GSS weights;
#    (b) an education skew correction from Voelkel et al.'s achieved-vs-
#    target gap (Table S12), since income has no analogous source and
#    party showed no skew there; (c) N-fold repeat generation per persona,
#    averaged to a raw mean before submission (see chat: 20 repeats,
#    raw mean, not rounded/thresholded).
# ---------------------------------------------------------------------

# Table 3 cross-quota targets (age_band x gender), rescaled to N ~ 18,000.
# Fill in the race split within each age_band x gender cell from Table 3's
# Male/Female-within-race breakdown -- reproduced here as age x gender only
# for brevity; extend to the full three-way cross before sampling for real,
# since Table 3 itself is a gender x age AND gender x race cross, not a
# single three-way table -- see the benchmark preregistration's own note
# that "cross quotas constrain the joint distribution... reducing the risk
# of imbalances such as too many young White women and too few older Black
# men that can arise with marginal quotas."
QUOTA_TARGETS_AGE_GENDER = {
    # (age_band, gender): target share of total N
    ("18-29", "Male"): 0.202 * 0.509, ("18-29", "Female"): 0.202 * 0.491,
    ("30-44", "Male"): 0.260 * 0.505, ("30-44", "Female"): 0.260 * 0.495,
    ("45-59", "Male"): 0.229 * 0.497, ("45-59", "Female"): 0.229 * 0.503,
    ("60+",   "Male"): 0.309 * 0.461, ("60+",   "Female"): 0.309 * 0.539,
}
QUOTA_TARGETS_RACE = {
    # race: target share of total N (gender split from Table 3 applied
    # separately if sampling race x gender jointly rather than nesting)
    "Asian / Asian American": 0.067, "Black / African American": 0.123,
    "Hispanic / Latino": 0.181, "Other": 0.027, "White / Caucasian": 0.602,
}

# Voelkel et al. Table S12: achieved vs. target education shares on a
# comparable opt-in panel. Used as a directional nudge, not a hard target
# -- apply to whichever GSS-pool education distribution you draw from,
# shifting share from "less than HS" toward "some college" / "bachelor's+"
# by roughly this ratio. Party showed no comparable skew in Voelkel and is
# left uncorrected; income has no analogous source at all (Voelkel didn't
# collect it) and is drawn from GSS as-is.
VOELKEL_EDUCATION_ACHIEVED_OVER_TARGET = {
    "less_than_hs_or_hs_grad": 0.29 / 0.37,   # ~0.78x -- undersampled
    "some_college":            0.33 / 0.28,   # ~1.18x -- oversampled
    "bachelors_or_higher":     0.38 / 0.36,   # ~1.06x -- oversampled
}

N_REPEATS_PER_PERSONA = 20

# ---------------------------------------------------------------------
# Model configs -- MareNostrum 5 ACC nodes: 4x H100 64GB per node.
# Qwen3-235B-A22B (bf16 or FP8, single- or multi-node) was tried and
# dropped -- FP8 checkpoint had broken tokenizer files, the single-node
# attempt risked not fitting in memory at all, and neither was ever
# validated with real generated data. llama33_70b_bf16 and qwen36_27b
# are the two working, validated configs going forward.
# Select via --model_config on the CLI (see driver block below).
# ---------------------------------------------------------------------

MODEL_CONFIGS = {
    "llama33_70b_bf16": {
        "model_path": "/gpfs/projects/bsc100/models/meta-llama/Llama-3.3-70B-Instruct",  # absolute path -- the earlier relative "./Llama-3.3-70B-Instruct" broke on restart from a different working directory
        "quantization": None,
        "num_nodes": 1,
        "tensor_parallel_size": 4,  # single node, 4 GPUs
        "base_url": "http://localhost:8000/v1",
        "launch_notes": """
Single-node launch, no multi-node Ray setup needed:

  vllm serve /gpfs/projects/bsc100/models/meta-llama/Llama-3.3-70B-Instruct \\
    --tensor-parallel-size 4 \\
    --port 8000 \\
    --max-model-len 6144  # right-sized to actual worst case (target study, longest stimulus + newsletter turn ~= 5k tokens, see chat), not a generic guess
""",
    },
    "qwen36_27b": {
        "model_path": "/gpfs/projects/bsc100/models/Qwen/Qwen3.6-27B",
        "quantization": None,
        "num_nodes": 1,
        "tensor_parallel_size": 4,  # single node, 4 GPUs -- dense 27B, no MoE multi-node complexity
        "base_url": "http://localhost:8000/v1",
        "launch_notes": """
Single node. Requires a specific module + env-var combination worked out
the hard way (see chat, Aug 14 2026) -- reproduce exactly, don't improvise:

  module load cuda/13.2
  module load gcc/13.2.0-nvidia-hpc-sdk gcc/15.2.0_nvptx-tools
  conda activate /gpfs/scratch/bsc100/max/megastudy_vllm_env

  export CC=/apps/ACC/GCC/13.2.0-nvidia-hpc-sdk/bin/gcc
  export CXX=/apps/ACC/GCC/13.2.0-nvidia-hpc-sdk/bin/g++
  export NVCC_CCBIN=/apps/ACC/GCC/13.2.0-nvidia-hpc-sdk/bin/g++
  export LD_LIBRARY_PATH=$(dirname $(gcc -print-file-name=libstdc++.so.6)):$LD_LIBRARY_PATH

  vllm serve /gpfs/projects/bsc100/models/Qwen/Qwen3.6-27B \\
    --tensor-parallel-size 4 \\
    --port 8000 \\
    --max-model-len 6144 \\  # right-sized to actual worst case (~5k tokens, see chat), frees KV cache for higher concurrency
    --reasoning-parser qwen3

WHY each piece is needed, so a future "simplify this" attempt doesn't just
reintroduce the same failures one at a time:
  - cuda/13.2 module: this conda env's own nvcc install (via
    --torch-backend=cu130) did NOT include a bundled nvcc -- confirmed
    directly, not assumed. Without the module, no nvcc exists at all.
  - gcc/13.2.0-nvidia-hpc-sdk (as CC/CXX/NVCC_CCBIN): nvcc rejects ICC
    entirely as a host compiler (not a version issue, ICC/oneAPI is never
    supported), and this is the gcc module actually paired with CUDA
    13.2 on this cluster. Plain gcc/13.2.0 (non-nvidia-hpc-sdk variant)
    was NOT tested and may or may not also work.
  - gcc/15.2.0_nvptx-tools (for LD_LIBRARY_PATH only, NOT as CC/CXX):
    needed purely for its libstdc++.so.6 -- confirmed via `strings |
    grep CXXABI` that gcc/13.2.0-nvidia-hpc-sdk's libstdc++ only goes up
    to CXXABI_1.3.14, one short of the CXXABI_1.3.15 a pip-installed
    dependency (libicui18n.so.78) requires. gcc 15's runtime library has
    it. Loading both modules together works; only borrow gcc 15's
    library path, not its compiler binaries.
  - --reasoning-parser qwen3: Qwen3.6 has thinking mode on by default
    (<think> blocks). CONFIRMED via curl test that this flag correctly
    strips reasoning out of `content` -- response.choices[0].message
    .content came back as clean JSON with reasoning: null, no <think>
    leakage. parse_response() needs NO changes for this model.
  - First launch takes ~5-6 minutes longer than Llama's: torch.compile
    took 316s for Qwen3.6's Gated DeltaNet kernels (one-time JIT compile,
    novel hybrid architecture, not precompiled into vllm 0.27.1). Size
    readiness-check timeouts accordingly (the 1800s ceiling in
    launch_generation_run.sh already covers this).

THIS is the WITH-THINKING variant (thinking mode left on, its default).
Thinking generates substantial hidden reasoning tokens per call on top of
the visible JSON answer, which inflates total generation volume roughly
10x over what the final answer length alone would suggest (see chat) --
budget wall time generously; a full target-study run (10 repeats, 550/
1100 scope) was still incomplete at the walltime ceiling in earlier
testing. See qwen36_27b_nothink below for the faster, thinking-disabled
sibling -- same model, same weights, only the serve-time flag differs.
""",
    },
    "qwen36_27b_nothink": {
        "model_path": "/gpfs/projects/bsc100/models/Qwen/Qwen3.6-27B",
        "quantization": None,
        "num_nodes": 1,
        "tensor_parallel_size": 4,
        "base_url": "http://localhost:8000/v1",
        "launch_notes": """
Identical model and toolchain to qwen36_27b above -- same module loads,
same env vars, same underlying weights. The ONLY difference is one extra
serve-time flag that disables Qwen3.6's thinking mode:

  vllm serve /gpfs/projects/bsc100/models/Qwen/Qwen3.6-27B \\
    --tensor-parallel-size 4 \\
    --port 8000 \\
    --max-model-len 6144 \\
    --reasoning-parser qwen3 \\
    --default-chat-template-kwargs '{"enable_thinking": false}'

This is intentionally its OWN MODEL_CONFIGS key, not a runtime flag on
qwen36_27b -- model_config is baked into every output filename
(run_<source>_<model_config>.csv / _raw_text.csv), so giving this its own
key is what keeps a with-thinking run and a without-thinking run from
silently overwriting each other's output when run as separate jobs.

Empirically validated (see chat, Aug 2026), not just a speed shortcut:
a within/between-persona variance decomposition comparing thinking vs.
no-thinking on identical personas showed no-thinking improved 18/26
outcomes (average ratio 0.582 -> 0.616), and this held up at 5x sample
scale (0.616 -> 0.636, same worst outcome -- behavior_flying -- and same
best outcome -- policy_general_1 -- both times). The two belief items
(belief_1, belief_2) were the one notable exception, doing WORSE without
thinking -- a real, disclosed tradeoff, not a clean win across the board.
Runs dramatically faster: full target-study scope went from an estimated
~30h (with thinking, pre-fix) to well under 2h in real full-scale testing.
""",
    },
}

GENERATION_TEMPERATURE = 0.9
GENERATION_TOP_P = 0.95
# Keep these IDENTICAL across every model/persona/repeat you generate --
# any difference confounds "model effect" or "persona effect" with
# "sampling effect" (see prompt_template.md).


# ---------------------------------------------------------------------
# 0b. Stimulus loading -- two distinct stimulus sets, never mixed.
#    Voelkel: 10 interventions + 3 control filler texts, for the two
#    Voelkel tests (section 9). Target: 16 interventions + 3 control
#    filler texts (pooled into one "control" condition), for the real
#    submission. CONDITIONS above is the TARGET study's condition list;
#    a separate VOELKEL_CONDITIONS list is used when running the pilot.
# ---------------------------------------------------------------------

VOELKEL_CONDITIONS = [
    "control",
    "high_social_distance", "purity_framing", "scientific_consensus_1",
    "gains_framing", "system_preservation", "scientific_consensus_2",
    "compatible_solution", "dire_but_solvable", "binding_framing", "warmth_framing",
]


def load_stimuli(source: str) -> dict:
    """
    source: "target" or "voelkel". Parses the condition -> stimulus text
    mapping out of the markdown/text reference files already on disk:
      - target_study_questionnaire_FULL.txt (target study, real 16
        interventions + 3 control texts, chronological session order)
      - voelkel_pilot_stimuli.md (Voelkel et al., 10 revised treatments
        + 3 control texts)
    Both files were built by hand earlier in this project from the
    original SI/questionnaire PDFs -- treat them as the source of truth,
    do not re-derive stimulus text from anywhere else.

    Returns {condition_label: stimulus_text}, where "control" maps to a
    LIST of the three filler texts (one is drawn at random per control-
    condition persona, matching how humans were actually assigned).
    """
    import re

    if source == "target":
        path = "target_study_questionnaire_FULL.txt"
        text = open(path).read()
        # Interventions: "### <Title>\n\n<body>" blocks between the
        # CONDITION section header and the control-conditions header.
        section = text.split("======================================================================\nCONDITION")[1]
        section = section.split("======================================================================\nPOST-TREATMENT")[0]

        # Control filler texts: "### control — filler text N of 3: <Title>\n\n<body>"
        control_texts = re.findall(
            r"### control — filler text \d of 3:.*?\n\n(.*?)(?=\n### |\Z)", section, re.S)
        control_texts = [t.strip() for t in control_texts]

        # Interventions: "### <Title>\n\n<body>", stopping before the next
        # "### " header. Title must match one of CONDITIONS[1:] exactly.
        stimuli = {"control": control_texts}
        for title in CONDITIONS[1:]:
            pattern = rf"### {re.escape(title)}\n\n(.*?)(?=\n### |\Z)"
            m = re.search(pattern, section, re.S)
            if not m:
                raise ValueError(f"Could not find intervention text for {title!r} in {path}")
            stimuli[title] = m.group(1).strip()
        return stimuli

    elif source == "voelkel":
        path = "voelkel_pilot_stimuli.md"
        text = open(path).read()
        section = text.split("## 10 Treatments")[1].split("## Outcome instrument")[0]
        treatments_block, _, control_block = section.partition("## 3 Control Conditions")

        # Treatments: "### N. <Title> (<citation>)\n\n<body>" up to the next "### " or "---"
        stimuli = {}
        for i, label in enumerate(VOELKEL_CONDITIONS[1:], start=1):
            m = re.search(rf"### {i}\. .*?\n\n(.*?)(?=\n---|\n### |\Z)", treatments_block, re.S)
            if not m:
                raise ValueError(f"Could not find treatment {i} ({label!r}) in {path}")
            stimulus = m.group(1).strip()
            # Strip trailing "**Note:** ..." pipeline-annotation paragraphs
            # added when this reference file was built -- not part of what
            # Voelkel's actual participants saw (e.g. warmth_framing's
            # note about its open-text task, kept for administration-
            # protocol context, not as stimulus content).
            stimulus = re.sub(r"\n\n\*\*Note:\*\*.*$", "", stimulus, flags=re.S).strip()
            stimuli[label] = stimulus

        control_texts = re.findall(r"### .+?\n(.*?)(?=\n---|\n### |\Z)", control_block, re.S)
        stimuli["control"] = [t.strip() for t in control_texts]
        return stimuli

    else:
        raise ValueError(f"source must be 'target' or 'voelkel', got {source!r}")


# ---------------------------------------------------------------------
# 0c. Prompt assembly and generation (vllm, OpenAI-compatible endpoint)
# ---------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = """You are simulating a single survey respondent, not an AI assistant. Fully
inhabit the persona below and answer every item as that person plausibly
would -- including if their honest answer is inconsistent, apathetic, or
skeptical. Do not moderate, hedge, or soften responses toward a "balanced"
or "safe" answer. Real respondents show a full range of views, including
strongly held ones you may not personally agree with. There are no correct
answers.

Persona:
{persona_json}

You will read a short passage, then answer a battery of survey questions
about it. Respond only in the requested structured format. Do not add
commentary, disclaimers, or explanations."""

# Full item wording per outcome key -- see prompt_template.md for the
# target study's battery (chronological, exact wording, funding_5
# inversion handled in build_derived_columns() post-hoc, not here) and
# the equivalent battery for Voelkel (voelkel_pilot_stimuli.md's
# "Outcome instrument" section). Loaded as a plain string constant rather
# than reproduced inline here, since it's long and belongs with the
# stimulus source it administers.
SURVEY_BATTERY_SCHEMA_TARGET = """{
  "trust_competent_1": <0-100>, "trust_intelligent_1": <0-100>, "trust_qualified_1": <0-100>,
  "trust_honest_1": <0-100>, "trust_ethical_1": <0-100>, "trust_sincere_1": <0-100>,
  "trust_concerned_1": <0-100>, "trust_improve_1": <0-100>, "trust_considerate_1": <0-100>,
  "trust_feedback_1": <0-100>, "trust_transparent_1": <0-100>, "trust_attention_1": <0-100>,
  "funding_5": <0-100>,
  "inst_trust_epa_1": <0-100>, "inst_trust_nasa_1": <0-100>, "inst_trust_noaa_1": <0-100>,
  "inst_trust_uni_1": <0-100>, "inst_trust_gov_1": <0-100>,
  "policy_1_1": <0-100>, "policy_2_1": <0-100>, "policy_3_1": <0-100>, "policy_4_1": <0-100>,
  "trust_post_1": <0-100>, "distrust_1": <0-100>,
  "donation": <integer 0-10>,
  "belief_post_1": <0-100>,
  "concern_1_1": <0-100>, "concern_2_1": <0-100>, "concern_3_1": <0-100>,
  "individual_meat_1": <0-100>, "individual_transport_1": <0-100>, "individual_solar_1": <0-100>,
  "individual_fly_1": <0-100>, "individual_talk_1": <0-100>, "individual_donate_1": <0-100>,
  "policy_general_1": <0-100>,
  "policy_specific_1_1": <0-100>, "policy_specific_2_1": <0-100>, "policy_specific_3_1": <0-100>,
  "policy_specific_4_1": <0-100>, "policy_specific_5_1": <0-100>, "policy_specific_6_1": <0-100>,
  "policy_specific_7_1": <0-100>
}"""

# Battery content as structured BLOCKS, not a fixed string -- lets
# render_survey_battery() (below) shuffle block order and within-block
# item order fresh on every call, matching the human study's own
# practice ("Secondary/tertiary outcome BLOCKS are in randomized order
# for humans", per the target study's preregistration) rather than every
# simulated respondent seeing items in the exact same fixed order every
# time (a previously undisclosed limitation -- see chat, Aug 2026). The
# JSON schema above stays canonical/fixed regardless of shuffle -- real
# human respondents never saw a JSON schema at all, it's purely a parsing
# artifact for this pipeline, not part of "item order" as experienced by
# a respondent, so there's nothing to randomize there; only the
# question-text blocks below are what a respondent (real or simulated)
# actually experiences in some order.
TARGET_BATTERY_BLOCKS = [
    {"intro": "Competence", "items": [
        ("trust_competent_1", "- How incompetent or competent are most climate scientists? (0 = Very incompetent ... 100 = Very competent) -> trust_competent_1"),
        ("trust_intelligent_1", "- How unintelligent or intelligent are most climate scientists? (0 = Very unintelligent ... 100 = Very intelligent) -> trust_intelligent_1"),
        ("trust_qualified_1", "- How unqualified or qualified are most climate scientists? (0 = Very unqualified ... 100 = Very qualified) -> trust_qualified_1"),
    ]},
    {"intro": "Integrity", "items": [
        ("trust_honest_1", "- How dishonest or honest are most climate scientists? (0 = Very dishonest ... 100 = Very honest) -> trust_honest_1"),
        ("trust_ethical_1", "- How unethical or ethical are most climate scientists? (0 = Very unethical ... 100 = Very ethical) -> trust_ethical_1"),
        ("trust_sincere_1", "- How insincere or sincere are most climate scientists? (0 = Very insincere ... 100 = Very sincere) -> trust_sincere_1"),
    ]},
    {"intro": "Benevolence", "items": [
        ("trust_concerned_1", "- How unconcerned or concerned are most climate scientists about people's wellbeing? (0 = Very unconcerned ... 100 = Very concerned) -> trust_concerned_1"),
        ("trust_improve_1", "- How uneager or eager are most climate scientists to improve others' lives? (0 = Very uneager ... 100 = Very eager) -> trust_improve_1"),
        ("trust_considerate_1", "- How inconsiderate or considerate are most climate scientists of others' interests? (0 = Very inconsiderate ... 100 = Very considerate) -> trust_considerate_1"),
    ]},
    {"intro": "Openness", "items": [
        ("trust_feedback_1", "- How open, if at all, are most climate scientists to feedback? (0 = Not open at all ... 100 = Very open) -> trust_feedback_1"),
        ("trust_transparent_1", "- How unwilling or willing are most climate scientists to be transparent? (0 = Very unwilling ... 100 = Very willing) -> trust_transparent_1"),
        ("trust_attention_1", "- How much or how little attention do climate scientists pay to other people's views? (0 = Very little attention ... 100 = A great deal of attention) -> trust_attention_1"),
    ]},
    {"intro": None, "items": [
        ("funding_5", "Do you think the federal government is spending too much, too little or about the right amount of money on climate change research? (0 = far too little, 50 = about the right amount, 100 = far too much) -> funding_5\nNOTE: this item is scored inverted downstream (funding_perceptions = 100 - funding_5) -- answer the raw item as worded above, the inversion happens in post-processing, not here."),
    ]},
    {"intro": "How much do you trust the following institutions? (0 = not at all ... 100 = very strongly)", "items": [
        ("inst_trust_epa_1", "- Environmental Protection Agency (EPA) -> inst_trust_epa_1"),
        ("inst_trust_nasa_1", "- National Aeronautics and Space Administration (NASA) -> inst_trust_nasa_1"),
        ("inst_trust_noaa_1", "- National Oceanic and Atmospheric Administration (NOAA) -> inst_trust_noaa_1"),
        ("inst_trust_uni_1", "- Universities and colleges -> inst_trust_uni_1"),
        ("inst_trust_gov_1", "- Federal government -> inst_trust_gov_1"),
    ]},
    {"intro": "To what extent do you agree or disagree with the following statements? (0 = Strongly disagree, 100 = Strongly agree)", "items": [
        ("policy_1_1", "- Climate scientists should work closely with policy makers to integrate scientific results into policy-making. -> policy_1_1"),
        ("policy_2_1", "- Climate scientists should actively advocate for specific policies. -> policy_2_1"),
        ("policy_3_1", "- Climate scientists should communicate their findings to policy makers. -> policy_3_1"),
        ("policy_4_1", "- Climate scientists should be more involved in the policy-making process. -> policy_4_1"),
    ]},
    {"intro": None, "items": [
        ("trust_post_1", "How much do you trust climate scientists? (0 = not at all ... 100 = very strongly) -> trust_post_1"),
        ("distrust_1", "How much do you distrust climate scientists? (0 = not at all ... 100 = very strongly) -> distrust_1"),
    ]},
    {"intro": None, "items": [
        ("donation", "Of the $10 bonus, how much would you like to donate to the American Meteorological Society (AMS)? (whole dollars, 0 to 10) -> donation"),
    ]},
    {"intro": None, "items": [
        ("belief_post_1", "How accurate do you think this statement is? \"Human activities are causing climate change.\" (0 = not at all accurate ... 100 = extremely accurate) -> belief_post_1"),
    ]},
    {"intro": "Please indicate your views on the following questions. (0-100 per its own anchors)", "items": [
        ("concern_1_1", "- How concerned are you about climate change? (0 = Not at all ... 100 = Extremely) -> concern_1_1"),
        ("concern_2_1", "- How serious a problem is climate change? (0 = Not at all ... 100 = Extremely) -> concern_2_1"),
        ("concern_3_1", "- Relative to other issues facing the U.S., how important is climate change? (0 = The least important issue ... 100 = The most important issue) -> concern_3_1"),
    ]},
    {"intro": "How likely are you to engage in the following activities in the next twelve months? (0 = Not likely at all ... 100 = Extremely likely)", "items": [
        ("individual_meat_1", "- Eat less meat -> individual_meat_1"),
        ("individual_transport_1", "- Walk, bicycle, carpool, or take public transportation more often instead of driving a vehicle by yourself -> individual_transport_1"),
        ("individual_solar_1", "- Install a solar panel -> individual_solar_1"),
        ("individual_fly_1", "- Go on less personal (non-business) air travel -> individual_fly_1"),
        ("individual_talk_1", "- Talk to friends and family about the importance of climate change -> individual_talk_1"),
        ("individual_donate_1", "- Donate to an environmental NGO -> individual_donate_1"),
    ]},
    {"intro": None, "items": [
        ("policy_general_1", "How much do you oppose or support the following statement? \"The U.S. government should do more to reduce global warming\" (0 = Strongly oppose ... 100 = Strongly support) -> policy_general_1"),
    ]},
    {"intro": "How much do you support or oppose the following policies? (0 = Strongly oppose ... 100 = Strongly support)", "items": [
        ("policy_specific_1_1", "- Raising taxes on fossil fuels (e.g., gas, oil, coal) -> policy_specific_1_1"),
        ("policy_specific_2_1", "- Expanding infrastructure for public transportation -> policy_specific_2_1"),
        ("policy_specific_3_1", "- Increasing the use of sustainable energy such as wind and solar energy -> policy_specific_3_1"),
        ("policy_specific_4_1", "- Protecting forested and land areas -> policy_specific_4_1"),
        ("policy_specific_5_1", "- Increasing taxes on carbon-intensive foods (e.g., beef and dairy products) -> policy_specific_5_1"),
        ("policy_specific_6_1", "- Investing more in green jobs and businesses -> policy_specific_6_1"),
        ("policy_specific_7_1", "- Introducing laws to keep waterways and oceans clean -> policy_specific_7_1"),
    ]},
]

TARGET_BATTERY_PREAMBLE = "Answer each item on its stated scale. Respond as JSON only, matching this schema EXACTLY -- no additional keys, no omitted keys, nothing beyond what is listed here:\n\n" + SURVEY_BATTERY_SCHEMA_TARGET + "\n\nPlease answer the following questions on how you perceive climate scientists."


def render_survey_battery(preamble: str, blocks: list, rng: np.random.Generator) -> str:
    """Renders a battery's block/item data into the final prompt text,
    with BOTH block order and within-block item order freshly shuffled
    per call. The preamble (opening instruction + canonical JSON schema)
    is never shuffled -- see TARGET_BATTERY_BLOCKS's comment for why the
    schema specifically stays fixed while the question text is what
    actually gets randomized.
    """
    block_order = rng.permutation(len(blocks))
    rendered_blocks = []
    for i in block_order:
        block = blocks[i]
        item_order = rng.permutation(len(block["items"]))
        item_texts = [block["items"][j][1] for j in item_order]
        if block["intro"]:
            rendered_blocks.append(block["intro"] + "\n" + "\n".join(item_texts))
        else:
            rendered_blocks.append("\n".join(item_texts))
    return preamble + "\n\n" + "\n\n".join(rendered_blocks)




NEWSLETTER_OFFER_PROMPT = """Learn more about climate science

If you'd like to learn more about climate science and solutions, you can subscribe to the newsletter by climate scientist Katharine Hayhoe. Her newsletter "Talking Climate" provides short, accessible updates on climate science and climate solutions for a general audience.

Signing up takes less than a minute. Please select the free subscription option -- there is no need to choose a paid version.

The link below will open the newsletter in a new tab. You can switch back to the current tab and continue the survey right away.

[Open Talking Climate newsletter (opens in a new tab)]

Note: Subscribing to this newsletter is optional.

Did you subscribe to the "Talking Climate" newsletter on the previous page?

Respond as JSON only: {"newsletter": "Yes" or "No"}"""

SURVEY_BATTERY_SCHEMA_VOELKEL = """{
  "belief_1": <0-100>, "belief_2": <0-100>, "belief_3": <0-100>,
  "concern_1": <0-100>, "concern_2": <0-100>, "concern_3": <0-100>,
  "policy_general_1": <0-100>, "policy_general_2": <0-100>, "policy_general_3": <0-100>,
  "behavior_petition": <0-100>, "behavior_join_group": <0-100>,
  "behavior_contact_official": <0-100>, "behavior_donate_group": <0-100>,
  "policy_specific_1": <0-100>, "policy_specific_2": <0-100>,
  "policy_specific_3": <0-100>, "policy_specific_4": <0-100>,
  "behavior_company_1": <0-100>, "behavior_company_2": <0-100>, "behavior_company_3": <0-100>,
  "behavior_meat": <0-100>, "behavior_transport": <0-100>, "behavior_bags": <0-100>,
  "behavior_flying": <0-100>, "behavior_local_food": <0-100>, "behavior_plastic": <0-100>,
  "donation_allocation": {
    "nature_conservancy": <0-100, ints summing to 100 across all 5>,
    "wwf": <0-100>, "edf": <0-100>, "nrdc": <0-100>, "sierra_club": <0-100>
  }
}"""

# See TARGET_BATTERY_BLOCKS's comment above for the full rationale --
# same structured, per-call-shuffled design, schema stays canonical/fixed.
VOELKEL_BATTERY_BLOCKS = [
    {"intro": "Belief in Climate Change (each item 0-100 on its own anchors):", "items": [
        ("belief_1", "- Do you think that the world's temperature probably has been going up over the past 100 years, or do you think this probably has not been happening? (0 = Extremely certain that the world's temperature has NOT been going up ... 100 = Extremely certain that the world's temperature has been going up) -> belief_1"),
        ("belief_2", "- If nothing is done to prevent it, do you think the world's temperature probably will go up over the next 100 years, or do you think the world's temperature probably will not go up over the next 100 years? (0 = Extremely certain that the world's temperature will NOT go up ... 100 = Extremely certain that the world's temperature will go up) -> belief_2"),
        ("belief_3", "- Assuming the world's temperature did increase over the past 100 years, do you think this increase was caused mostly by things people did, mostly by natural causes, or about equally by things people did and by natural causes? (0 = Mostly by things people did ... 100 = Mostly by natural causes -- NOTE reverse direction vs. the other two belief items) -> belief_3"),
    ]},
    {"intro": "Climate Change Concern (0-100 per its own anchors):", "items": [
        ("concern_1", "- How concerned are you about climate change? (0 = Not at all ... 100 = Extremely) -> concern_1"),
        ("concern_2", "- How serious a problem is climate change? (0 = Not at all ... 100 = Extremely) -> concern_2"),
        ("concern_3", "- Relative to other issues facing the US, how important is climate change? (0 = The least important issue ... 100 = The most important issue) -> concern_3"),
    ]},
    {"intro": "How much do you oppose or support the following statements: (0 = Strongly oppose, 100 = Strongly support)", "items": [
        ("policy_general_1", "- The U.S. government should do more to reduce greenhouse gas emissions. -> policy_general_1"),
        ("policy_general_2", "- The U.S. government should do more to increase energy efficiency. -> policy_general_2"),
        ("policy_general_3", "- The U.S. government should do more to reduce global warming. -> policy_general_3\n(NOTE: this third item is the ONLY one of these three the target study also asks, as policy_general_1 -- treat it separately from the mean of all three when comparing to the target study.)"),
    ]},
    {"intro": "How likely are you to engage in the following activities in the next twelve months? (0 = Not likely at all, 100 = Extremely likely)", "items": [
        ("behavior_petition", "- Sign a petition in support of protecting the environment. -> behavior_petition"),
        ("behavior_join_group", "- Join or renew membership of an environmental group. -> behavior_join_group"),
        ("behavior_contact_official", "- Write a letter or call a government official to support environmental protection. -> behavior_contact_official"),
        ("behavior_donate_group", "- Give money to an environmental group. -> behavior_donate_group"),
    ]},
    {"intro": "How much do you oppose or support the following policies? (0 = Strongly oppose, 100 = Strongly support)", "items": [
        ("policy_specific_1", "- Require electric utilities to produce more electricity from renewable energy sources. -> policy_specific_1"),
        ("policy_specific_2", "- Ban the construction of new coal-fired power plants. -> policy_specific_2"),
        ("policy_specific_3", "- Release new federal oil and gas permits to increase the production of fossil fuels. -> policy_specific_3"),
        ("policy_specific_4", "- Remove existing direct US federal and state subsidies to oil and gas companies. -> policy_specific_4"),
    ]},
    {"intro": "How much do you oppose or support the following statements: (0 = Strongly oppose, 100 = Strongly support)", "items": [
        ("behavior_company_1", "- Companies should do more to reduce greenhouse gas emissions. -> behavior_company_1"),
        ("behavior_company_2", "- Companies should do more to increase energy efficiency. -> behavior_company_2"),
        ("behavior_company_3", "- Companies should do more to reduce global warming. -> behavior_company_3"),
    ]},
    {"intro": "How likely are you to engage in the following activities in the next twelve months? (0 = Not likely at all, 100 = Extremely likely)", "items": [
        ("behavior_meat", "- Eat less meat. -> behavior_meat"),
        ("behavior_transport", "- Walk, bicycle, carpool, or take public transportation more often instead of driving a vehicle by yourself. -> behavior_transport"),
        ("behavior_bags", "- Use reusable bags more often when you visit the grocery store. -> behavior_bags"),
        ("behavior_flying", "- Go on less personal (non-business) air travel. -> behavior_flying"),
        ("behavior_local_food", "- Eat more local food (produced within 100 miles). -> behavior_local_food"),
        ("behavior_plastic", "- Use less plastic. -> behavior_plastic"),
    ]},
    {"intro": None, "items": [
        ("donation_allocation", "You have the option to donate up to $1 of your pay to one or multiple of the following organizations: The Nature Conservancy, World Wildlife Fund (WWF), Environmental Defense Fund (EDF), Natural Resources Defense Council (NRDC), and Sierra Club. You have 100 cents total to donate. Please indicate how many cents (if any) you would like to donate to each organization -> donation_allocation (must sum to 100)"),
    ]},
]

VOELKEL_BATTERY_PREAMBLE = "Answer each item on its stated scale. Respond as JSON only, matching this schema EXACTLY -- no additional keys, no omitted keys, nothing beyond what is listed here:\n\n" + SURVEY_BATTERY_SCHEMA_VOELKEL


def build_messages(persona_row: pd.Series, stimulus_text: str,
                    battery_preamble: str, battery_blocks: list,
                    rng: np.random.Generator) -> list:
    """One persona x condition x repeat -> the message list for one
    call_model() invocation. Matches prompt_template.md's turn structure:
    system (persona) -> user (stimulus) -> user (survey battery).

    battery_preamble/battery_blocks + rng, not a precomputed string --
    render_survey_battery() shuffles block AND within-block item order
    FRESH on every call (see TARGET_BATTERY_BLOCKS's comment for why),
    so this needs the raw block data and an rng, not a single static
    prompt string shared across every call in a run.
    """
    persona_json = persona_row[["gender", "age_band", "race", "education",
                                 "income", "party"]].to_json()
    battery_text = render_survey_battery(battery_preamble, battery_blocks, rng)
    return [
        {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(persona_json=persona_json)},
        {"role": "user", "content": stimulus_text},
        {"role": "user", "content": battery_text},
    ]


def call_model(messages: list, model_config: str = "llama33_70b_bf16",
               temperature: float = GENERATION_TEMPERATURE,
               top_p: float = GENERATION_TOP_P) -> str:
    """
    Calls a locally-served vllm OpenAI-compatible endpoint, per the config
    named in MODEL_CONFIGS (see that dict's launch_notes for the actual
    vllm serve command -- launch it separately, not from this script,
    before calling this function).
    """
    import openai
    cfg = MODEL_CONFIGS[model_config]
    client = openai.OpenAI(base_url=cfg["base_url"], api_key="none")
    resp = client.chat.completions.create(
        model=cfg["model_path"], messages=messages,
        temperature=temperature, top_p=top_p,
        response_format={"type": "json_object"},
    )
    return resp.choices[0].message.content


def parse_response(raw: str, expected_keys: list = None) -> dict:
    """Parse the model's JSON response with validation, not just a bare
    json.loads(). Mirrors the human data cleaning script's own tolerance
    for imperfect responses (item G.2 of the registration form).
    """
    import json
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        # TODO: retry-on-malformed-JSON (re-call the model with a
        # "your last response wasn't valid JSON, try again" follow-up),
        # rather than silently dropping the respondent.
        raise

    if expected_keys:
        missing = set(expected_keys) - set(parsed.keys())
        if missing:
            raise ValueError(f"Response missing expected keys: {missing}")

    # Range clipping -- a model occasionally emits e.g. 105 on a 0-100
    # scale; clip rather than silently keep out-of-range values that would
    # corrupt downstream variance/mean calculations.
    for k, v in parsed.items():
        if isinstance(v, (int, float)) and k != "donation":
            parsed[k] = max(0, min(100, v))

    # donation_allocation (Voelkel) or donation (target, $0-10 whole-
    # dollar) -- TODO: validate donation sums to 100 for Voelkel's 5-org
    # split, and that target's donation is an integer 0-10.

    return parsed



def load_gss_pool(gss_waves=(2018, 2021, 2022, 2024),
                   path="gss_pooled_2018_2021_2022_2024.csv"):
    """
    Loads the flat extract written out from R (see chat: gssr::gss_get_yr
    per wave, row-bound, decoded via haven::as_factor(only_labelled=TRUE)
    -- NOT zap_labels() -- so every categorical column carries GSS's own
    real text labels rather than raw integer codes, and written via
    readr::write_csv or arrow::write_parquet). Columns expected: id, year,
    wtssps, age, sex, racecen1, hispanic, degree, income16, partyid, class,
    region, relig, reborn, reliten, consci, hompop. NOTE: srcbelt was
    dropped from the extract -- it's retired from the public 2024 GSS
    release ("available via the sensitive data process" only per the 2024
    GSS Codebook R3), so it would silently produce all-missing values for
    the 2024 wave if pooled alongside 2018/2021/2022. Use xnorcsiz instead
    if an urbanicity proxy is wanted for realism (it remains public).

    Applies within-year weight normalization: each wave contributes equal
    sampling probability to the pool, while preserving each wave's own
    relative weights (matches the project's v1 approach) -- i.e. w_pooled
    = wtssps / sum(wtssps within that year), NOT a raw pooled wtssps.

    Recodes GSS's own text labels to the target study's exact codebook
    levels (persona_schema.md's "Exact level sets"). Race, income, and the
    hispanic ethnicity check are all verified against the real extract
    (see the dicts and value sets below). Education remains a documented
    lossy collapse (GSS's 5-level degree has no Master's/Doctorate split;
    the target's 6-level education does) -- accept and disclose it for
    item H.2 of the registration form rather than treating it as solved.
    """
    df = pd.read_csv(path)
    df = df[df["year"].isin(gss_waves)].copy()

    # Explicit numeric coercion for wtssps (and age) -- don't trust
    # read_csv's dtype inference. If even one row in a column has
    # non-numeric content, pandas can read the WHOLE column as string,
    # which fails silently three calls deep (w / w.sum() raising
    # TypeError inside a groupby.transform, far from the actual cause).
    # errors="coerce" turns anything unparseable into NaN instead, and we
    # warn on how many rows that affected rather than let it fail opaquely.
    # "89 or older" is GSS's disclosure-driven top-coding for age in some
    # waves, not missingness -- recode it to 89 before numeric coercion so
    # these respondents aren't silently dropped alongside genuine
    # nonresponse ("no answer", "iap").
    df["age"] = df["age"].replace({"89 or older": "89"})

    for numeric_col in ("wtssps", "age"):
        before_na = df[numeric_col].isna().sum()
        df[numeric_col] = pd.to_numeric(df[numeric_col], errors="coerce")
        newly_na = df[numeric_col].isna().sum() - before_na
        if newly_na > 0:
            print(f"WARNING: {newly_na} rows in '{numeric_col}' were non-numeric "
                  f"and coerced to NaN -- inspect df[pd.to_numeric(df['{numeric_col}'], "
                  f"errors='coerce').isna()]['{numeric_col}'].unique() to see what they contained.")
    df = df.dropna(subset=["wtssps", "age"])  # can't weight or quota-match rows with missing values here

    # Within-year normalized weight -> equal sampling probability per wave
    df["w_pooled"] = df.groupby("year")["wtssps"].transform(lambda w: w / w.sum())

    # --- gender ---
    df["gender"] = df["sex"].map({"male": "Male", "female": "Female"})

    # --- race: match on racecen1's own text labels, hispanic overrides ---
    # Verified against the real extract (gss_needed$racecen1, Aug 2026):
    # white, black or african american, american indian or alaska native,
    # asian indian, chinese, filipino, japanese, korean, vietnamese,
    # other asian, other pacific islander, some other race, hispanic,
    # no answer, don't know, iap, skipped on web.
    RACECEN1_TO_TARGET = {
        "white": "White / Caucasian",
        "black or african american": "Black / African American",
        "hispanic": "Hispanic / Latino",  # racecen1's own write-in mention, secondary to the `hispanic` ethnicity variable below
        "asian indian": "Asian / Asian American",
        "chinese": "Asian / Asian American",
        "filipino": "Asian / Asian American",
        "japanese": "Asian / Asian American",
        "korean": "Asian / Asian American",
        "vietnamese": "Asian / Asian American",
        "other asian": "Asian / Asian American",
        "american indian or alaska native": "Other",
        "other pacific islander": "Other",  # judgment call -- target's codebook has no separate NHPI category; documented for H.2
        "some other race": "Other",
        # "no answer", "don't know", "iap", "skipped on web" -> left
        # unmapped -> NaN, i.e. missing, not "Other" -- a real "Other"
        # response and a non-response are not the same thing and
        # shouldn't collapse together.
    }

    def _recode_race(row):
        # Verified against the real extract (gss_needed$hispanic, Aug
        # 2026): "not hispanic" plus four positive Hispanic-origin values
        # (mexican/mexican american/chicano, puerto rican, cuban, another
        # hispanic/latino/spanish origin) and four nonresponse codes (no
        # answer, don't know, iap, skipped on web). The nonresponse codes
        # are NOT "not hispanic" but also aren't a positive Hispanic
        # response -- treat as missing, not as Hispanic/Latino by default,
        # which the earlier provisional version would have done.
        HISPANIC_ORIGIN_VALUES = {
            "mexican, mexican american, chicano/a", "puerto rican", "cuban",
            "another hispanic, latino, or spanish origin",
        }
        hispanic_val = str(row.get("hispanic", "")).lower()
        if hispanic_val in HISPANIC_ORIGIN_VALUES:
            return "Hispanic / Latino"
        if hispanic_val == "not hispanic":
            return RACECEN1_TO_TARGET.get(str(row.get("racecen1", "")).lower())  # None (NaN) if unmapped
        return None  # nonresponse on `hispanic` (no answer / don't know / iap / skipped on web) -> missing, not guessed
    df["race"] = df.apply(_recode_race, axis=1)

    # --- education: LOSSY, see docstring ---
    degree_to_target = {
        "less than high school": "Less than high school",
        "high school": "High school diploma / GED",
        "associate/junior college": "Some college or Associate's degree",
        "bachelor's": "Bachelor's degree",
        "graduate": "Master's degree / Professional degree",  # no Doctorate split -- see TODO below
    }
    df["education"] = df["degree"].str.lower().map(degree_to_target)
    # TODO: split "graduate" into Master's vs Doctorate -- GSS's `degree`
    # doesn't carry this distinction; consider `educ` (years of schooling)
    # as a secondary signal, or accept and document the collapse.

    # --- income: verified against the real extract (gss_needed$income16,
    # Aug 2026), assigned by bracket-midpoint to the target's 5 brackets.
    # Three GSS brackets straddle a target boundary; documented individually.
    income16_to_target = {
        "under $1,000": "Less than $30,000", "$1,000 to $2,999": "Less than $30,000",
        "$3,000 to $3,999": "Less than $30,000", "$4,000 to $4,999": "Less than $30,000",
        "$5,000 to $5,999": "Less than $30,000", "$6,000 to $6,999": "Less than $30,000",
        "$7,000 to $7,999": "Less than $30,000", "$8,000 to $9,999": "Less than $30,000",
        "$10,000 to $12,499": "Less than $30,000", "$12,500 to $14,999": "Less than $30,000",
        "$15,000 to $17,499": "Less than $30,000", "$17,500 to $19,999": "Less than $30,000",
        "$20,000 to $22,499": "Less than $30,000", "$22,500 to $24,999": "Less than $30,000",
        "$25,000 to $29,999": "Less than $30,000",
        "$30,000 to $34,999": "$30,000 to $55,999", "$35,000 to $39,999": "$30,000 to $55,999",
        "$40,000 to $49,999": "$30,000 to $55,999",
        "$50,000 to $59,999": "$30,000 to $55,999",  # straddles $56k boundary; midpoint $55,000 falls under it
        "$60,000 to $74,999": "$56,000 to $99,999", "$75,000 to $89,999": "$56,000 to $99,999",
        "$90,000 to $109,999": "$56,000 to $99,999",  # straddles $100k boundary; midpoint $99,999.5 falls just under it
        "$110,000 to $129,999": "$100,000 to $167,999", "$130,000 to $149,999": "$100,000 to $167,999",
        "$150,000 to $169,999": "$100,000 to $167,999",  # straddles $168k boundary; only $2k of $20k span falls above it -- majority overlap agrees with midpoint here
        "$170,000 or over": "$168,000 or more",
        # "refused", "don't know", "skipped on web" -> left unmapped -> NaN
    }
    df["income"] = df["income16"].str.lower().map(income16_to_target)

    # --- party: verified against the real extract (gss_needed$partyid,
    # Aug 2026): strong democrat, not very strong democrat, independent
    # close to democrat, independent (neither, no response), independent
    # close to republican, not very strong republican, strong republican,
    # other party, no answer.
    #
    # DELIBERATE CHOICE, not a default: GSS's "close to democrat"/"close
    # to republican" leaners come from a follow-up asked only to
    # respondents who FIRST answered "Independent" on the same branching
    # stem question the target study itself uses ("...Republican, a
    # Democrat, an Independent, or what?", with no lean follow-up in the
    # target's own instrument). A GSS leaner therefore answered
    # "Independent" on the question the target study actually asks -- so
    # leaners map to Independent here, NOT to their leaned party, even
    # though the opposite (folding leaners into their leaned party) is
    # common practice in political-science analysis for other purposes.
    # Document this choice for item H.2 -- it's a real modeling decision.
    partyid_to_target = {
        "strong democrat": "Democrat", "not very strong democrat": "Democrat",
        "independent, close to democrat": "Independent",
        "independent (neither, no response)": "Independent",
        "independent, close to republican": "Independent",
        "not very strong republican": "Republican", "strong republican": "Republican",
        "other party": "Other",
        # "no answer" -> left unmapped -> NaN, genuine nonresponse
    }
    df["party"] = df["partyid"].str.lower().map(partyid_to_target)

    return df


def apply_cross_quota_matching(gss_pool: pd.DataFrame, n_total: int, seed: int = 2026) -> pd.DataFrame:
    """
    Draws n_total whole GSS respondent records such that the age_band x
    gender marginal matches QUOTA_TARGETS_AGE_GENDER and the race marginal
    matches QUOTA_TARGETS_RACE. Cell target size = n_total * age_gender_share
    * race_share -- independence is assumed ONLY across these two crosses,
    never across all six moderators (that's the trap flagged in
    persona_schema.md: independent draws on all six would produce
    implausible joint combinations at whatever rate the marginals multiply
    out to). Within each cell, whole GSS respondent records are drawn, so
    education/income/party ride along at their true observed joint rate.

    NOTE: this only implements the two crosses Table 3 actually gives
    (gender x age, gender x race), not a true three-way age x gender x
    race table -- see QUOTA_TARGETS_AGE_GENDER's own comment. Extend with
    a real three-way table before the actual submission; this is a
    documented simplification for the pilot.
    """
    rng = np.random.default_rng(seed)

    def _age_band(age):
        if age < 30:
            return "18-29"
        if age < 45:
            return "30-44"
        if age < 60:
            return "45-59"
        return "60+"

    # Require ALL SIX moderator fields to be non-null before a GSS record
    # is eligible for the draw, not just age/gender/race. A persona with
    # income=NaN can't be coherently roleplayed by the LLM and isn't a
    # valid Tier 1 submission row -- catching this here, at pool-build
    # time, rather than leaving nulls to surface downstream in the
    # generated data (which is how this bug was actually found).
    pool = gss_pool.dropna(subset=["age", "gender", "race", "education", "income", "party"]).copy()
    pool["age_band"] = pool["age"].apply(_age_band)

    drawn_frames = []
    skipped_cells = []
    replace_fallback_cells = []
    for (age_band, gender), age_gender_share in QUOTA_TARGETS_AGE_GENDER.items():
        for race, race_share in QUOTA_TARGETS_RACE.items():
            # Independence assumed only across these two crosses (see docstring)
            cell_n = round(n_total * age_gender_share * race_share)
            if cell_n == 0:
                continue
            cell_pool = pool[(pool.age_band == age_band) & (pool.gender == gender) & (pool.race == race)]
            if len(cell_pool) == 0:
                skipped_cells.append((age_band, gender, race, cell_n))
                continue
            # Check EFFECTIVE pool size (rows with positive weight) as a
            # first-pass heuristic, THEN try/except as the actual
            # guarantee -- a prior version relied on the positive-weight
            # count alone and still hit pandas' "Weighted sampling cannot
            # be achieved with replace=False" at full submission scale
            # (likely a floating-point edge case: a w_pooled value
            # technically >0 but small enough for pandas' internal
            # routine to treat as unselectable, or a stray NaN weight --
            # w_pooled isn't in the complete-case dropna() filter above).
            # Rather than chase pandas' exact internal precision
            # threshold further, catch the failure directly and fall back
            # to replace=True unconditionally -- guaranteed correct
            # regardless of the exact numerical cause. See chat, Aug 2026.
            n_positive_weight = (cell_pool["w_pooled"] > 0).sum()
            replace = n_positive_weight < cell_n  # cheap first-pass guess, not relied on alone
            try:
                drawn = cell_pool.sample(n=cell_n, replace=replace, random_state=rng.integers(1e9),
                                          weights=cell_pool["w_pooled"])
            except ValueError:
                if not replace:
                    replace_fallback_cells.append((age_band, gender, race, cell_n, n_positive_weight))
                    drawn = cell_pool.sample(n=cell_n, replace=True, random_state=rng.integers(1e9),
                                              weights=cell_pool["w_pooled"])
                else:
                    raise  # already replace=True and still failing -- a genuinely different problem, don't mask it
            drawn_frames.append(drawn)

    if replace_fallback_cells:
        print(f"WARNING: {len(replace_fallback_cells)} cells needed a replace=True fallback "
              f"despite passing the positive-weight pre-check (pandas' internal constraint is "
              f"stricter than the pre-check alone) -- {replace_fallback_cells[:5]}"
              f"{'...' if len(replace_fallback_cells) > 5 else ''}")

    if skipped_cells:
        # TODO: log/report these for the disclosure form -- an empty GSS
        # cell means that stratum's education/income/party has to come
        # from a neighboring race/age_band cell instead, or the quota
        # target for that cell silently isn't met. Don't let this fail
        # silently; surface it.
        print(f"WARNING: {len(skipped_cells)} quota cells had zero matching GSS "
              f"respondents and were skipped: {skipped_cells}")

    return pd.concat(drawn_frames, ignore_index=True)


def apply_education_skew_correction(persona_pool: pd.DataFrame, seed: int = 2026) -> pd.DataFrame:
    """
    Nudges the pool's education marginal toward
    VOELKEL_EDUCATION_ACHIEVED_OVER_TARGET, resampling education WITHIN
    each (age_band, gender, race) stratum so the cross-quota matching from
    apply_cross_quota_matching() isn't undone. Party and income are left
    untouched -- no comparable skew evidence exists for party (Voelkel's
    achieved was ~= target across all 7 categories) and no source exists
    for income at all (Voelkel didn't collect it).

    Mechanism: within each stratum, oversample/undersample rows by
    education tier according to the achieved/target ratio, via weighted
    resampling with replacement at the stratum's own size (so stratum
    sizes from the cross-quota step are preserved exactly).
    """
    rng = np.random.default_rng(seed)

    def _edu_tier(edu):
        if edu in ("Less than high school", "High school diploma / GED"):
            return "less_than_hs_or_hs_grad"
        if edu == "Some college or Associate's degree":
            return "some_college"
        return "bachelors_or_higher"

    persona_pool = persona_pool.copy()
    persona_pool["_edu_tier"] = persona_pool["education"].apply(_edu_tier)
    persona_pool["_edu_weight"] = persona_pool["_edu_tier"].map(VOELKEL_EDUCATION_ACHIEVED_OVER_TARGET)

    corrected_frames = []
    for (age_band, gender, race), stratum in persona_pool.groupby(["age_band", "gender", "race"]):
        weights = stratum["_edu_weight"] * stratum["w_pooled"]
        if weights.sum() == 0:
            corrected_frames.append(stratum)  # nothing to correct against -- keep as-is
            continue
        corrected = stratum.sample(n=len(stratum), replace=True, random_state=rng.integers(1e9),
                                    weights=weights)
        corrected_frames.append(corrected)

    result = pd.concat(corrected_frames, ignore_index=True)
    return result.drop(columns=["_edu_tier", "_edu_weight"])


def build_persona_pool(n_per_condition: int = 500, n_control: int = 1000,
                        conditions: list = None, seed: int = None) -> pd.DataFrame:
    """Top-level persona construction: GSS pool -> cross-quota match ->
    education correction -> one persona record per (profile, condition)
    row. Returns columns: profile_id, condition, gender, age_band, race,
    education, income, party -- matching persona_schema.md exactly.

    Draws a FRESH independent persona set per condition from the same
    corrected distribution, rather than reusing identical people across
    conditions -- matches the human study's own between-subjects design,
    where no participant appears in more than one condition.

    seed: if None (the default), a fresh high-entropy seed is drawn from
    the OS per run -- genuinely different draws across separate runs.
    Pass an explicit int for exact reproducibility on request.

    PREVIOUSLY (see chat, Aug 2026) this called apply_cross_quota_matching()
    and apply_education_skew_correction() with NO seed argument at all,
    meaning every call silently fell back to those functions' own
    hardcoded default (seed=2026) -- identical every time, not just
    across separate runs but ACROSS EVERY CONDITION WITHIN A SINGLE RUN
    TOO. Confirmed directly (not just suspected): with the same seed and
    inputs, apply_cross_quota_matching() produces byte-identical draws,
    so every one of the 15 non-control conditions in a run was drawing
    the exact same set of individuals, differing only in which condition
    label got attached afterward -- directly contradicting this
    docstring's own "fresh independent persona set per condition" claim.
    Fixed here by deriving a genuinely independent child seed per
    condition (and separately for the cross-quota-match and education-
    correction steps within each condition) via numpy's own recommended
    SeedSequence.spawn() mechanism, rather than reusing one seed
    everywhere -- the correct way to get N independent-but-reproducible
    streams from one parent seed, not an ad hoc offset.
    """
    conditions = conditions or CONDITIONS
    non_control = [c for c in conditions if c != "control"]

    if seed is None:
        seed = np.random.SeedSequence().entropy % (2**31 - 1)
    print(f"build_persona_pool: base seed = {seed} (record this if exact reproduction is ever needed)")

    # 2 child seeds per condition (cross-quota-match, education-correction)
    # + 2 more for control -- SeedSequence.spawn() gives genuinely
    # independent streams, not just differently-offset copies of one seed.
    n_children_needed = 2 * (len(non_control) + 1)
    child_seeds = [s.generate_state(1)[0] for s in np.random.SeedSequence(seed).spawn(n_children_needed)]

    gss_pool = load_gss_pool()

    persona_frames = []
    for i, condition in enumerate(non_control):
        matched = apply_cross_quota_matching(gss_pool, n_per_condition, seed=int(child_seeds[2*i]))
        corrected = apply_education_skew_correction(matched, seed=int(child_seeds[2*i + 1]))
        corrected["condition"] = condition
        persona_frames.append(corrected)

    control_seed_a, control_seed_b = child_seeds[-2], child_seeds[-1]
    control_matched = apply_cross_quota_matching(gss_pool, n_control, seed=int(control_seed_a))
    control_corrected = apply_education_skew_correction(control_matched, seed=int(control_seed_b))
    control_corrected["condition"] = "control"
    persona_frames.append(control_corrected)

    pool = pd.concat(persona_frames, ignore_index=True)
    pool["profile_id"] = [f"persona_{i:06d}" for i in range(len(pool))]
    return pool[["profile_id", "condition", "gender", "age_band", "race", "education", "income", "party"]]


def expand_repeats(persona_pool: pd.DataFrame, n_repeats: int = N_REPEATS_PER_PERSONA) -> pd.DataFrame:
    """One row per (persona, condition, repeat) -- this is the generation
    grid to actually run through call_model(). n_repeats=20 per the chat
    decision. Same temperature/top_p held fixed across all 20 repeats of
    a given persona -- differences should come only from sampling
    stochasticity, not from varying generation settings.
    """
    expanded = persona_pool.loc[persona_pool.index.repeat(n_repeats)].reset_index(drop=True)
    expanded["repeat_id"] = expanded.groupby("profile_id").cumcount()
    return expanded


def average_repeats(raw_draws: pd.DataFrame, group_cols=("profile_id", "condition")) -> pd.DataFrame:
    """Collapse N_REPEATS_PER_PERSONA raw generations per persona to one
    submission row via RAW MEAN -- no rounding or thresholding of
    donation or newsletter, per the chat decision. Keep raw_draws itself
    around separately as the within-persona-stochasticity diagnostic
    (e.g. per-persona SD across the 20 draws, compared against Voelkel's
    Table S13 test-retest reliabilities as a real-world reference point
    for how much repeat-measurement noise is even plausible) -- this
    function only produces the submission file, it does not replace that
    diagnostic step.
    """
    id_cols = [c for c in raw_draws.columns if c not in (*group_cols, "repeat_id")
               and raw_draws[c].dtype.kind not in "if"]
    numeric_cols = [c for c in raw_draws.columns if raw_draws[c].dtype.kind in "if"]
    return (raw_draws
            .groupby(list(group_cols), as_index=False)
            .agg({**{c: "first" for c in id_cols}, **{c: "mean" for c in numeric_cols}}))


def build_pooled_ensemble(submission_paths: list, profile_id_prefix_by_model: dict = None) -> pd.DataFrame:
    """Ensemble via POOLING, not pointwise averaging -- see chat: these push
    distributional spread in OPPOSITE directions in theory. Pooling mixes two
    models' response distributions together (each row stays fully one model
    or the other). EMPIRICALLY (Voelkel pilot, Aug 2026), pooled variance
    landed near the sample-size-weighted AVERAGE of the two models'
    individual variances, not above the better one -- the "mixing increases
    spread" benefit only materializes when the two models disagree
    substantially in central tendency, which Llama/Qwen3.6 mostly didn't on
    this data. Don't assume pooling beats the better individual model;
    check empirically each time.

    UPDATE: pointwise averaging turned out to be POSSIBLE with independently-
    generated runs after all, not requiring a dedicated matched-persona
    generation setup -- see build_pointwise_ensemble() below. Both
    apply_cross_quota_matching() and apply_education_skew_correction()
    default to seed=2026 and are never called with a varied seed per run,
    so two independent runs against the SAME gss_pooled csv produce the
    IDENTICAL underlying persona set (confirmed: profile_id + condition
    joins cleanly across independently-generated Llama and Qwen3.6 runs,
    100% demographic match). This is convenient here but is an accidental
    property of unvaried seeding, not a designed guarantee -- don't rely on
    it if either apply_cross_quota_matching() or apply_education_skew_
    correction() is ever called with an explicit non-default seed, or if
    the underlying GSS csv changes between runs.

    submission_paths: list of CSV paths, each a completed run_<source>_
    <model_config>.csv from this pipeline (one per model). Concatenates
    them into one larger respondent pool. profile_id_prefix_by_model:
    optional {path: prefix} to disambiguate profile_ids across models if
    they were drawn from independent, potentially-overlapping persona
    pools (e.g. two separate GSS draws could coincidentally reuse the
    same profile_id numbering) -- prevents silent id collisions when
    concatenated.
    """
    frames = []
    for path in submission_paths:
        df = pd.read_csv(path)
        if profile_id_prefix_by_model and path in profile_id_prefix_by_model:
            df["profile_id"] = profile_id_prefix_by_model[path] + "_" + df["profile_id"].astype(str)
        frames.append(df)

    pooled = pd.concat(frames, ignore_index=True)

    dupe_ids = pooled["profile_id"].duplicated().sum()
    if dupe_ids > 0:
        print(f"WARNING: {dupe_ids} duplicate profile_id values after pooling -- "
              f"pass profile_id_prefix_by_model to disambiguate, or verify this is "
              f"expected (e.g. intentionally reusing the same persona set across models).")

    print(f"Pooled ensemble: {len(pooled)} total rows "
          f"({', '.join(f'{len(f)} from {p}' for f, p in zip(frames, submission_paths))})")
    print(pooled["condition"].value_counts())

    return pooled


def build_pointwise_ensemble(submission_paths: list) -> pd.DataFrame:
    """Ensemble via PERSONA-LEVEL (pointwise) averaging -- averages each
    matched persona's numeric answers ACROSS models, item by item. This is
    the mechanism the chat specifically asked for over pooling: same idea
    as average_repeats(), just averaging across MODELS instead of across
    repeats WITHIN one model. Mechanically shrinks variance relative to
    either individual model (same bias-variance tradeoff as repeat-
    averaging) -- trades point-accuracy for less spread. Given under-
    dispersion has been the dominant recurring problem, this is a real cost
    worth weighing, not a free upgrade; document the choice for H.2/J.1.

    REQUIRES the same underlying personas across all input files (matched
    profile_id + condition, same demographics) -- this holds for the
    existing Llama/Qwen3.6 Voelkel runs (confirmed, see chat and
    build_pooled_ensemble()'s docstring) because of unvaried default
    seeding, NOT by design. Verifies this explicitly before averaging
    rather than assuming it -- raises rather than silently averaging
    together rows that aren't actually the same persona.
    """
    demo_cols = ["gender", "age_band", "race", "education", "income", "party"]
    frames = [pd.read_csv(p) for p in submission_paths]

    # Verify demographics actually match across all files before averaging.
    base = frames[0][["profile_id", "condition"] + demo_cols].drop_duplicates()
    for i, f in enumerate(frames[1:], start=1):
        check = f[["profile_id", "condition"] + demo_cols].drop_duplicates()
        merged_check = base.merge(check, on=["profile_id", "condition"], suffixes=("", "_other"))
        if len(merged_check) < len(base):
            raise ValueError(f"File {i} ({submission_paths[i]}) is missing "
                              f"{len(base) - len(merged_check)} profile_id+condition combinations "
                              f"present in file 0 -- not the same persona set, can't average pointwise.")
        mismatches = sum((merged_check[c] != merged_check[f"{c}_other"]).sum() for c in demo_cols)
        if mismatches > 0:
            raise ValueError(f"File {i} ({submission_paths[i]}) has {mismatches} demographic field "
                              f"mismatches against file 0 for matched profile_id+condition -- these are "
                              f"NOT the same personas, pointwise averaging would be invalid. Use "
                              f"build_pooled_ensemble() instead if the persona sets genuinely differ.")

    combined = pd.concat(frames, ignore_index=True)
    id_cols = ["profile_id", "condition"] + demo_cols
    numeric_cols = [c for c in combined.columns
                    if combined[c].dtype.kind in "if" and c not in ("repeat_id",) and c not in id_cols]
    # Non-numeric, non-id columns (donation_allocation's dict-as-string,
    # summary/thought from Qwen's occasional extra fields, model_config)
    # can't be meaningfully averaged across models -- kept as "first"
    # (i.e. NOT truly ensembled) rather than silently dropped. donation_
    # allocation specifically deserves real per-org averaging eventually;
    # flagged here as a known simplification, not implemented.
    other_cols = [c for c in combined.columns if c not in id_cols + numeric_cols]

    averaged = (combined
                .groupby(["profile_id", "condition"], as_index=False)
                .agg({**{c: "first" for c in demo_cols},
                      **{c: "mean" for c in numeric_cols},
                      **{c: "first" for c in other_cols}}))

    print(f"Pointwise ensemble: {len(averaged)} personas averaged across "
          f"{len(submission_paths)} models ({len(combined)} total input rows)")
    print("NOTE: donation_allocation and any text fields (summary/thought) are NOT "
          "truly averaged -- 'first' value kept as a placeholder, see docstring.")

    return averaged


def _extract_schema_keys(schema_str: str) -> list:
    """Pulls the TOP-LEVEL JSON key names out of a SURVEY_BATTERY_PROMPT_*
    string's schema block, rather than hand-duplicating the list
    separately (which would drift out of sync the first time either
    prompt is edited). Tracks brace depth explicitly -- a flat regex over
    the whole block would also match keys nested inside sub-objects (e.g.
    Voelkel's donation_allocation: {nature_conservancy: ..., wwf: ...} --
    those are NOT top-level keys in the parsed response and checking for
    them would make every Voelkel response fail validation)."""
    import re
    keys, depth = [], 0
    for match in re.finditer(r'[{}]|"(\w+)":', schema_str):
        token = match.group(0)
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
        elif depth == 1:  # only capture keys immediately inside the OUTERMOST braces
            keys.append(match.group(1))
    return keys


EXPECTED_KEYS_TARGET = _extract_schema_keys(SURVEY_BATTERY_SCHEMA_TARGET)
EXPECTED_KEYS_VOELKEL = _extract_schema_keys(SURVEY_BATTERY_SCHEMA_VOELKEL)


def generate_raw_draws(expanded: pd.DataFrame, stimuli: dict,
                        battery_preamble: str, battery_blocks: list,
                        model_config: str, concurrency: int,
                        include_newsletter: bool = False,
                        expected_keys: list = None) -> pd.DataFrame:
    """Shared generation loop -- one row in `expanded` (a persona x
    condition x repeat combination) in, one raw parsed response row out.
    Used by both the normal run path and --diagnostic_repeats, so the two
    modes generate identically and only differ in what happens to the
    result afterward (averaged vs. left raw for variance decomposition).

    battery_preamble/battery_blocks, not a precomputed battery string --
    each call renders its OWN freshly block/item-shuffled battery text
    (see render_survey_battery()) rather than every persona in the run
    seeing the exact same fixed item order. A previously undisclosed
    limitation (see chat, Aug 2026) -- the human study itself randomizes
    secondary/tertiary outcome block order per its own preregistration,
    and every simulated respondent was getting an identical, unvarying
    order regardless.

    expected_keys: pass EXPECTED_KEYS_TARGET / EXPECTED_KEYS_VOELKEL (or
    None to skip the check). PREVIOUSLY the main battery call's
    parse_response() was never given expected_keys at all (only the
    newsletter follow-up was) -- a response missing most/all requested
    fields did NOT raise, it silently produced an all-null row. This is
    exactly how Qwen3.6's 16 broken Voelkel rows happened (Warmth Framing
    task-confusion + ~12 unexplained scattered failures, see chat) --
    invisible until someone happened to check df.isna().sum() after the
    fact. Now a response missing expected keys raises, gets caught by the
    existing try/except, and is excluded + reported via the "_error"
    mechanism like any other failure -- visible in the run's own output,
    not just discoverable by manual inspection later.

    include_newsletter=True (target study only -- Voelkel has no
    newsletter analogue) sends the newsletter offer as a genuine SECOND
    turn, continuing the same conversation with the model's own prior
    reply as the assistant turn, per prompt_template.md's design. This
    was previously documented but never actually implemented -- the
    single-call battery has no "newsletter" key, so build_derived_columns
    crashed looking for a column that was never generated (see chat).
    Doubles the number of model calls for target-study runs; there's no
    way around that and still ask the question as its own turn.

    vLLM's continuous batching serves many concurrent requests nearly as
    fast as one -- a sequential loop (one blocking call at a time) was
    measured at "Running: 1 reqs" in the vllm log, meaning the GPU sits
    mostly idle waiting on the client. Threaded since these are I/O-bound
    HTTP calls, not CPU-bound work -- the GIL doesn't matter here.
    """
    def _generate_one(persona_row):
        stim = stimuli["control"] if persona_row.condition == "control" else stimuli[persona_row.condition]
        if isinstance(stim, list):  # control: pick one of the three filler texts per respondent
            stim = np.random.choice(stim)
        # Fresh, unseeded generator PER CALL -- safe under ThreadPoolExecutor
        # (each thread gets its own independent instance, no shared RNG state
        # across threads) and gives genuine per-call item-order variety. Not
        # tied to the run-level persona-construction seed (see build_persona_pool)
        # since item-order variety doesn't need the same documented,
        # reproducible-on-request property that persona sampling does.
        battery_rng = np.random.default_rng()
        messages = build_messages(persona_row, stim, battery_preamble, battery_blocks, battery_rng)
        try:
            raw = call_model(messages, model_config=model_config)
            parsed = parse_response(raw, expected_keys=expected_keys)
            if include_newsletter:
                followup_messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": NEWSLETTER_OFFER_PROMPT},
                ]
                raw_newsletter = call_model(followup_messages, model_config=model_config)
                parsed_newsletter = parse_response(raw_newsletter, expected_keys=["newsletter"])
                parsed["newsletter"] = parsed_newsletter.get("newsletter")
        except Exception as e:
            # Don't let one bad response (malformed JSON, missing key, a
            # dropped connection) kill a run that's otherwise fine --
            # surface it and keep going. Rows with a "_error" column are
            # NOT silently included downstream; filter them before
            # averaging/analysis and look at how many there were.
            return {**persona_row.to_dict(), "model_config": model_config, "_error": str(e)}
        return {**persona_row.to_dict(), "model_config": model_config, "_raw_text": raw, **parsed}

    from concurrent.futures import ThreadPoolExecutor, as_completed
    raw_rows = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(_generate_one, row) for _, row in expanded.iterrows()]
        for i, future in enumerate(as_completed(futures)):
            raw_rows.append(future.result())
            if (i + 1) % max(1, len(futures) // 20) == 0:  # progress every ~5%
                print(f"  generated {i + 1}/{len(futures)}", flush=True)
    raw_draws = pd.DataFrame(raw_rows)

    n_errors = raw_draws["_error"].notna().sum() if "_error" in raw_draws.columns else 0
    if n_errors > 0:
        print(f"WARNING: {n_errors}/{len(raw_draws)} generations failed and were excluded -- "
              f"check raw_draws[raw_draws['_error'].notna()] for the error messages.")
        raw_draws = raw_draws[raw_draws["_error"].isna()].drop(columns=["_error"])
    return raw_draws


def run_diagnostic_repeats(source: str, model_config: str, concurrency: int,
                            n_personas: int, n_repeats: int) -> pd.DataFrame:
    """Decomposes WHY control-condition variance_ratio is low (see chat:
    0.048-0.058 for belief, 0.32-0.40 for concern, stable across a 3x
    scale-up, so not a sampling-noise artifact). Two possible stories that
    look identical in a single-repeat run but are very different problems:

      (a) small within-persona variance AND small between-persona variance
          -> the model gives essentially the same answer regardless of
          WHICH persona it's told to be or which draw it's on. Alignment-
          flattening, hard to fix with prompt tweaks alone.
      (b) large within-persona variance but small between-persona variance
          -> the model is noisy but isn't really conditioning on the
          persona at all, just wobbling around one center regardless of
          who's asked. A prompt-salience problem, more fixable (make the
          persona more load-bearing in the instructions).

    Draws n_personas CONTROL-condition personas only (this is where the
    under-dispersion finding came from) and repeats each n_repeats times,
    WITHOUT averaging, then reports the within/between decomposition per
    outcome. Deliberately narrow scope (control only, no interventions) --
    this is a cheap diagnostic probe, not a run meant to be scored.
    """
    pool = build_persona_pool(n_per_condition=1, n_control=n_personas, conditions=["control"])
    stimuli = load_stimuli(source)
    battery_preamble = TARGET_BATTERY_PREAMBLE if source == "target" else VOELKEL_BATTERY_PREAMBLE
    battery_blocks = TARGET_BATTERY_BLOCKS if source == "target" else VOELKEL_BATTERY_BLOCKS
    expected_keys = EXPECTED_KEYS_TARGET if source == "target" else EXPECTED_KEYS_VOELKEL
    expanded = expand_repeats(pool, n_repeats=n_repeats)
    raw_draws = generate_raw_draws(expanded, stimuli, battery_preamble, battery_blocks, model_config, concurrency,
                                    expected_keys=expected_keys)

    numeric_outcomes = [c for c in raw_draws.columns
                        if raw_draws[c].dtype.kind in "if" and c not in ("repeat_id",)]

    print(f"\n=== Within/between-persona variance decomposition "
          f"({n_personas} personas x {n_repeats} repeats, control condition only) ===")
    print(f"{'outcome':<28} {'within_var':>12} {'between_var':>12} {'between/(within+between)':>26}")
    for outcome in numeric_outcomes:
        by_persona = raw_draws.groupby("profile_id")[outcome]
        within_var = by_persona.var(ddof=0).mean()   # avg spread WITHIN a persona across repeats
        between_var = by_persona.mean().var(ddof=0)  # spread of persona MEANS from each other
        total = within_var + between_var
        ratio = between_var / total if total > 0 else float("nan")
        print(f"{outcome:<28} {within_var:>12.2f} {between_var:>12.2f} {ratio:>26.3f}")
    print("\nHigh ratio (closer to 1) = between-persona variance dominates -- personas are "
          "genuinely being differentiated, within-persona noise is small. Low ratio (closer "
          "to 0) = within-persona noise dominates or everything is just flat -- the model "
          "isn't meaningfully conditioning on WHO the persona is.")

    return raw_draws


# ---------------------------------------------------------------------
# 9. Voelkel et al. as validation: TWO separate tests, not one, because
#    the overlap with the target study is narrower than "same domain"
#    suggests. Only concern_mean, policy_general_1, and behavior_mean are
#    literally adapted from Voelkel's own instrument (same source cited
#    in questionnaire.txt); belief_post_1 and policy_specific_mean cite
#    Vlasceanu 2024 instead; the primary trust outcome and most secondary
#    outcomes have no Voelkel analogue at all. Only gender and party are
#    scored moderators in both studies.
# ---------------------------------------------------------------------

# Match strength differs per outcome, verified against Voelkel SI Tables
# S2-S3's exact item wording (Aug 2026):
#   - concern_mean: TRUE verbatim match, all 3 items identical wording.
#   - policy_general_1: the target study's item is a SINGLE item ("The
#     U.S. government should do more to reduce global warming"), which is
#     only the THIRD of Voelkel's 3-item policy scale, not the full mean.
#     Compare against Voelkel's third item specifically, not their pooled
#     policy_general construct, or this test compares different things.
#   - behavior_mean: only 3 of 6 items overlap (meat, transport, air
#     travel match; Voelkel's reusable bags/local food/plastic vs. the
#     target's solar panels/talking to others/NGO donation do NOT). A
#     mean-to-mean comparison here is a partial-construct match, not a
#     verbatim one -- weight this result accordingly, don't treat it with
#     the same confidence as concern_mean.
VOELKEL_SHARED_OUTCOMES = ["concern_mean", "policy_general_1", "behavior_mean"]
# donation is construct-comparable only (different org, different stake
# size -- Voelkel's is a $1/100-cent stake across 5 orgs, NOT $10 as
# earlier assumed; the target's is $10/1-org) -- include separately, never
# pooled with the exact-wording set above.
VOELKEL_SHARED_OUTCOMES_LOOSE = VOELKEL_SHARED_OUTCOMES + ["donation"]
VOELKEL_SHARED_MODERATORS = ["gender", "party"]

# Human reference effects, transcribed from Voelkel et al. SI Tables S18a
# (belief) and S19a (concern) -- (estimate, se) tuples per condition,
# consolidated here since this data was rebuilt by hand three separate
# times earlier in this project across ad-hoc analysis scripts. Only
# these two outcomes have published per-condition treatment-effect tables
# available (Table S16 gives control-condition means/SDs for others, but
# not full treatment-effect tables) -- the calibration below is fit on
# these two outcomes only, not Voelkel's full battery. Document this as a
# two-outcome anchor, not a full-battery one, for H.2.
VOELKEL_CONDITION_LABELS = {
    "control": "Control", "high_social_distance": "High Social Distance Framing",
    "purity_framing": "Purity Framing", "scientific_consensus_1": "Scientific Consensus 1",
    "gains_framing": "Gains Framing", "system_preservation": "System Preservation Framing",
    "scientific_consensus_2": "Scientific Consensus 2", "compatible_solution": "Compatible Solution Framing",
    "dire_but_solvable": "Dire But Solvable Framing", "binding_framing": "Binding Framing",
    "warmth_framing": "Warmth Framing",
}
HUMAN_VOELKEL_BELIEF = {  # Table S18a: (b, se)
    "Scientific Consensus 2": (3.12, 0.38), "Compatible Solution Framing": (1.84, 0.39),
    "System Preservation Framing": (1.69, 0.37), "Scientific Consensus 1": (1.52, 0.39),
    "Gains Framing": (1.34, 0.37), "Purity Framing": (1.03, 0.37),
    "Dire But Solvable Framing": (0.62, 0.36), "High Social Distance Framing": (0.57, 0.37),
    "Binding Framing": (0.19, 0.35), "Warmth Framing": (-0.34, 0.35),
}
HUMAN_VOELKEL_CONCERN = {  # Table S19a: (b, se)
    "Purity Framing": (2.47, 0.38), "System Preservation Framing": (2.28, 0.37),
    "Gains Framing": (1.90, 0.39), "Dire But Solvable Framing": (1.81, 0.37),
    "High Social Distance Framing": (1.46, 0.37), "Scientific Consensus 2": (1.30, 0.36),
    "Compatible Solution Framing": (0.94, 0.36), "Binding Framing": (0.56, 0.34),
    "Scientific Consensus 1": (0.28, 0.36), "Warmth Framing": (-0.76, 0.36),
}


def run_voelkel_unit_test(human_voelkel_df, synth_voelkel_df, control_val="control"):
    """TEST 1 -- true unit test, treatment-independent. Runs ONLY on
    control-condition responses for the three exact-wording shared
    outcomes, so it doesn't depend on interventions matching at all: pass
    or fail here is about whether the persona pipeline produces plausible
    baseline response distributions and demographic baselines for
    constructs we can check directly against real Voelkel human data,
    nothing about treatment-effect recovery.
    """
    dist_results, baseline_results, parity_results = [], [], []
    for outcome in VOELKEL_SHARED_OUTCOMES:
        h_vals = human_voelkel_df.loc[human_voelkel_df.condition == control_val, outcome].dropna().values
        l_vals = synth_voelkel_df.loc[synth_voelkel_df.condition == control_val, outcome].dropna().values
        dist_results.append({"outcome": outcome, **compare_distributions(h_vals, l_vals, outcome)})

        baseline_results.append(compare_demographic_baselines(
            human_voelkel_df, synth_voelkel_df, outcome, VOELKEL_SHARED_MODERATORS, control_val
        ).assign(outcome=outcome))

        parity_results.append(demographic_parity_gap(
            human_voelkel_df, synth_voelkel_df, outcome, VOELKEL_SHARED_MODERATORS, control_val
        ).assign(outcome=outcome))

    return {
        "distributions": pd.DataFrame(dist_results),
        "demographic_baselines": pd.concat(baseline_results, ignore_index=True),
        "demographic_parity_gaps": pd.concat(parity_results, ignore_index=True),
    }


def fit_voelkel_calibration(submission_path: str) -> dict:
    """TEST 2 -- calibration prior, fit against Voelkel's two outcomes with
    published per-condition treatment-effect tables (belief, concern --
    see VOELKEL_CONDITION_LABELS / HUMAN_VOELKEL_BELIEF / _CONCERN above).
    NOT a full-battery fit -- only two outcomes have the published (b, se)
    tables needed; document this as a two-outcome anchor, not Voelkel's
    full battery, for H.2.

    Computes REAL synthetic ATEs and SEs via an HC2-robust OLS (matching
    the benchmark's own estimation approach), not just point estimates --
    se_l is needed for beta_adj's noise correction. Returns
    {alpha, beta, beta_adj, pairs, n_pairs} -- pairs is the raw
    estimate_h/estimate_l/se_h/se_l table, kept for inspection, not just
    the fitted coefficients.
    """
    df = pd.read_csv(submission_path)
    if "belief_mean" not in df.columns:
        df = build_derived_columns_voelkel(df)
    df["condition_label"] = df["condition"].map(VOELKEL_CONDITION_LABELS)

    def synth_ate_se(outcome):
        clean = df.dropna(subset=[outcome])
        fit = smf.ols(f"{outcome} ~ C(condition_label, Treatment(reference='Control'))",
                       data=clean).fit(cov_type="HC2")
        rows = fit.params.index[fit.params.index.str.contains("condition_label")]
        return pd.DataFrame({
            "condition_label": [r.split("T.")[-1].rstrip("]") for r in rows],
            "estimate_l": fit.params[rows].values, "se_l": fit.bse[rows].values,
        })

    frames = []
    for outcome, human_ref in [("belief_mean", HUMAN_VOELKEL_BELIEF), ("concern_mean", HUMAN_VOELKEL_CONCERN)]:
        synth = synth_ate_se(outcome)
        human_df = pd.DataFrame([{"condition_label": k, "estimate_h": v[0], "se_h": v[1]}
                                  for k, v in human_ref.items()])
        pairs = human_df.merge(synth, on="condition_label")
        pairs["outcome"] = outcome
        frames.append(pairs)

    pairs_all = pd.concat(frames, ignore_index=True)
    calib = run_calibration_pooled(pairs_all)
    calib["pairs"] = pairs_all
    calib["n_pairs"] = len(pairs_all)
    return calib


def apply_calibration(raw_ate: float, alpha: float, beta: float) -> float:
    """Applies a fitted calibration correction to ONE raw synthetic ATE:
    ATE_corrected = alpha + beta * ATE_raw. A linear transform of a POINT
    ESTIMATE (an already-computed treatment effect), not something applied
    to raw respondent-level scores -- run this on each target-study ATE
    (per intervention x outcome) after estimating it, not on synth_df
    directly.
    """
    return alpha + beta * raw_ate





if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["voelkel", "target"], default="voelkel",
                         help="voelkel = pilot testbed; target = real submission")
    parser.add_argument("--n_per_condition", type=int, default=500)
    parser.add_argument("--n_control", type=int, default=1000)
    parser.add_argument("--n_repeats", type=int, default=N_REPEATS_PER_PERSONA)
    parser.add_argument("--model_config", choices=list(MODEL_CONFIGS.keys()),
                         default="llama33_70b_bf16",
                         help="which vllm-served model to generate against -- "
                              "must match whichever config's launch_notes you "
                              "actually started the vllm server with")
    parser.add_argument("--concurrency", type=int, default=32,
                         help="number of concurrent requests to vllm. A sequential "
                              "loop leaves the GPU mostly idle (vllm log shows "
                              "'Running: 1 reqs') -- vLLM's continuous batching "
                              "wants many in flight at once. Start around 32 and "
                              "watch 'GPU KV cache usage' in the vllm log: raise "
                              "if it stays low, lower if requests start queueing "
                              "or KV cache usage approaches 100%.")
    parser.add_argument("--seed", type=int, default=None,
                         help="persona-construction seed. Default (unset) draws a fresh "
                              "high-entropy seed per run -- genuinely different persona "
                              "draws across runs and across conditions within a run (see "
                              "build_persona_pool()'s docstring for why this default "
                              "changed). Pass an explicit int only if exact reproduction "
                              "of a specific prior run's persona set is needed.")
    parser.add_argument("--smoke_test", action="store_true",
                         help="tiny run (1 condition, 5 personas, 1 repeat) to catch "
                              "prompt/schema/parsing bugs before spending real compute")
    parser.add_argument("--diagnostic_repeats", type=int, default=0,
                         help="if >0, skip the normal run entirely and instead decompose "
                              "control-condition variance into within-persona vs "
                              "between-persona components, using this many repeats per "
                              "persona (no averaging). See run_diagnostic_repeats().")
    parser.add_argument("--diagnostic_n_personas", type=int, default=10,
                         help="number of control-condition personas to use with "
                              "--diagnostic_repeats. Kept small on purpose -- cheap.")
    args = parser.parse_args()

    if args.diagnostic_repeats > 0:
        run_diagnostic_repeats(args.source, args.model_config, args.concurrency,
                                args.diagnostic_n_personas, args.diagnostic_repeats)
        raise SystemExit(0)

    if args.smoke_test:
        conditions = (VOELKEL_CONDITIONS[:2] if args.source == "voelkel" else CONDITIONS[:2])
        n_per_condition, n_control, n_repeats = 5, 5, 1
    else:
        conditions = VOELKEL_CONDITIONS if args.source == "voelkel" else CONDITIONS
        n_per_condition, n_control, n_repeats = args.n_per_condition, args.n_control, args.n_repeats

    # 1. Persona pool -- GSS-sourced, cross-quota-matched, education-corrected.
    pool = build_persona_pool(n_per_condition, n_control, conditions=conditions, seed=args.seed)

    # 2. Stimuli + survey battery for the chosen source.
    stimuli = load_stimuli(args.source)
    battery_preamble = TARGET_BATTERY_PREAMBLE if args.source == "target" else VOELKEL_BATTERY_PREAMBLE
    battery_blocks = TARGET_BATTERY_BLOCKS if args.source == "target" else VOELKEL_BATTERY_BLOCKS
    expected_keys = EXPECTED_KEYS_TARGET if args.source == "target" else EXPECTED_KEYS_VOELKEL

    # 3. Expand to repeats, generate, parse.
    expanded = expand_repeats(pool, n_repeats=n_repeats)
    raw_draws = generate_raw_draws(expanded, stimuli, battery_preamble, battery_blocks, args.model_config, args.concurrency,
                                    include_newsletter=(args.source == "target"),
                                    expected_keys=expected_keys)

    # Save raw text separately, for qualitative inspection (e.g. "what did
    # the model actually say for condition X") -- kept OUT of the
    # submission file itself; _raw_text isn't a scored field and isn't
    # something a Tier 1 CSV should contain.
    raw_text_path = f"{'smoke_test' if args.smoke_test else 'run'}_{args.source}_{args.model_config}_raw_text.csv"
    demo_cols = ["gender", "age_band", "race", "education", "income", "party"]
    raw_draws[["profile_id", "condition", "repeat_id"] + demo_cols + ["_raw_text"]].to_csv(raw_text_path, index=False)
    print(f"Raw model text saved to: {raw_text_path}")
    raw_draws_for_averaging = raw_draws.drop(columns=["_raw_text"])

    # 4. Average the 20 repeats down to one row per persona -- raw mean,
    #    no rounding/thresholding (see chat).
    synth_df = average_repeats(raw_draws_for_averaging)
    if args.source == "target":
        synth_df = build_derived_columns(synth_df)  # funding_perceptions inversion etc.
    else:
        synth_df = build_derived_columns_voelkel(synth_df)

    if args.source == "voelkel":
        # 5a. TEST 1 -- control-condition-only, three exact-wording shared
        #     outcomes. A real pass/fail check.
        # unit_test_results = run_voelkel_unit_test(human_voelkel_df, synth_df)
        # 5b. TEST 2 -- two-outcome calibration anchor (belief, concern --
        #     the only Voelkel outcomes with published per-condition
        #     effect tables). Produces (alpha, beta, beta_adj) to carry
        #     into the real target-study predictions via apply_calibration().
        # calib = fit_voelkel_calibration(out_path)
        pass
    else:
        # 6. Real submission: write synth_df to the Tier 1 CSV format per
        #    the benchmark's own column spec, ready for the Zenodo deposit.
        # synth_df.to_csv("submission_tier1.csv", index=False)
        pass

    # ---------------------------------------------------------------
    # Smoke-test / sanity output. Runs regardless of --smoke_test, but is
    # what actually gives you something to look at, since sections 5a/5b/6
    # above are still stubbed. A clean run with no exceptions tells you
    # nothing about whether the GENERATED DATA is sane -- check this.
    # ---------------------------------------------------------------
    run_label = "smoke_test" if args.smoke_test else "run"
    out_path = f"{run_label}_{args.source}_{args.model_config}.csv"
    synth_df.to_csv(out_path, index=False)

    print(f"\n=== Run summary ({args.source}, {args.model_config}) ===")
    print(f"Personas x conditions generated: {len(pool)}")
    print(f"Raw draws (before averaging, {n_repeats} repeats each): {len(raw_draws)}")
    print(f"Final synth_df rows (after averaging): {len(synth_df)}")
    print(f"Saved to: {out_path}")

    print("\n--- Conditions present ---")
    print(synth_df["condition"].value_counts())

    print("\n--- Moderator distribution (sanity check vs. persona_schema.md) ---")
    for mod in MODERATORS:
        print(f"\n{mod}:")
        print(synth_df[mod].value_counts())

    numeric_cols = [c for c in synth_df.columns if synth_df[c].dtype.kind in "if"]
    print("\n--- Numeric outcome ranges (flag anything outside its expected 0-100 or 0-10 scale) ---")
    print(synth_df[numeric_cols].describe().T[["min", "max", "mean", "std"]])

    print("\n--- Nulls per column (parse_response failures or missing keys would show up here) ---")
    nulls = synth_df.isna().sum()
    print(nulls[nulls > 0] if nulls.sum() > 0 else "None")

    print("\n--- Sample row, full detail ---")
    print(synth_df.iloc[0].to_string())
