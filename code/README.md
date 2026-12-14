# Pipeline code (Qwen3.6-27B (thinking disabled))

Added in a later version of this deposit. The prediction file in `../predictions/` is unchanged and still matches the SHA-256 in `../metadata.json`.

- `pilot_pipeline.py`: the complete generation pipeline exactly as run on MareNostrum 5 (last modified 2026-08-19, jobs started 2026-08-22). It defines the four prompt constants named in registration item C.1: `SYSTEM_PROMPT_TEMPLATE`, `TARGET_BATTERY_PREAMBLE`, `TARGET_BATTERY_BLOCKS`, `NEWSLETTER_OFFER_PROMPT` (plus `render_survey_battery()` and `SURVEY_BATTERY_SCHEMA_TARGET`).
- `launch_generation_run_*.sh`: the SLURM scripts that started the vLLM server and the pipeline for the production runs.
- `voelkel_pilot_stimuli.md`, `target_study_questionnaire_FULL.txt`, `gss_pooled_2018_2021_2022_2024.csv`: input files the pipeline reads from its working directory.
- `build_submission.R`: converts the pipeline's internal run file into the 33-column Tier 1 submission file.

Usage: `python3 pilot_pipeline.py --source target --n_per_condition 550 --n_control 1100 --n_repeats 10 --model_config <qwen36_27b_nothink|llama33_70b_bf16> --concurrency <n>` with a running vLLM server (see the launch scripts). Persona sampling and item order are unseeded by default (see registration F.1), so a rerun gives a statistically equivalent, not identical, draw. Raw response logs are in the separate Zenodo records referenced in registration K.2.
