# AGENTS

## First-Stage Goal
This repository is in the first stage of a parallel strategy-development setup.

The goal is to:
- share one frozen canonical upstream input
- isolate downstream experiment outputs
- compare sidecar strategy lines under one fixed protocol

This stage does not implement full experiment lineage.

## Roles
- `orchestrator`
  - freezes canonical input before new worktrees start
  - maintains the comparison protocol
  - reviews outputs and decides upgrade order
- `runtime-architecture`
  - may edit only config, loader, CLI, and related tests for downstream output namespacing
- `strategy-daily-selector`
  - may edit only daily-selector strategy logic and its private, namespaced sidecar comparison outputs
- `strategy-regime-quantile`
  - may edit only regime-quantile strategy logic and its private, namespaced sidecar comparison outputs

## Canonical Input Rule
- `data/processed/` is treated as frozen canonical input for first-stage strategy lines.
- Each new worktree must hydrate the same canonical `data/processed/` into its local ignored directory before running strategy work.
- Strategy worktrees must consume that local copy as read-only input.

First-stage strategy lines must not rerun:
- `prepare-data`
- `build-features`
- `train-forecast`
- `run-robustness`

They must not commit changes that alter shared canonical processed or forecast inputs.

## Path Rule
- `experiment_id` is used only for downstream output isolation in stage one.
- Only these outputs are namespaced:
  - `backtest.output_dir`
  - `paths.tables_dir`
  - `paths.notes_dir`
  - `paths.figures_dir`
- Shared canonical paths remain unchanged:
  - `dataset.processed_dir`
  - `forecast_output_root`
  - `data_sources.output_dir`
  - `comparison_report`

## Comparison Protocol
- Sidecar strategy lines do not enter `deployable_strategy_ids` in stage one.
- Final stage-one comparison asks which sidecar is worth upgrading into a formal deployable candidate.
- Full backtest is the final decision surface.
- `thesis_core_eval` and `thesis_gap_diagnosis` are narrative support only.
- Robustness is not first-stage decision evidence.

The fixed protocol is:
- shared split windows
- shared canonical input
- shared battery spec
- `discharge_only + manual 15 EUR/MWh`
- `planning_horizon_hours = 48`
- `execution_horizon_hours = 24`
- `tuning_split = validation`
- `strategy_selection_metric = net_profit_after_degradation`
- unchanged tie-break logic
- fixed benchmarks: `spread_threshold`, `point_forecast`

## Required Sidecar Outputs
Each strategy line must emit a namespaced:
- `experiment_manifest.json`
- handoff file

The manifest must include at least:
- `experiment_id`
- `git_commit_sha`
- `config_path`
- split windows
- canonical input fingerprint
- protocol identifiers
- selected parameters

## Merge Order
- Always merge `infra-runtime` first.
- Strategy lines rebase or merge on top of `infra-runtime`.
- Before `infra-runtime` lands, strategy lines must not invent their own path protocol.
