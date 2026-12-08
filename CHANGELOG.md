# Changelog

## Unreleased

### Added
- `docs/research/2026-12-08_research_gaps_and_contributions.md`: research-gap
  analysis and proposed thesis contributions (proposal only; no new results).
- C1, DP-aware rank control:
  - `rank-policy` (`energy` | `debiased`) and `rank-noise-z` run-config keys.
  - `privacy.aggregate_noise_variance`.
  - The rank controller now tracks accumulated DP noise per `B` column.
  - `rank_schedule.csv` gains `rank_policy`, `aggregate_noise_variance`,
    `signal_energy` and `accumulated_noise_variance`; private
    `train_rounds.csv` gains `aggregate_noise_variance`.
  - `run_adapter_suite.py` gains `--rank-policies`, `--rank-noise-z`,
    `--max-colluders` and `--max-stragglers`.
  - Protocol: `docs/protocols/2026-12_c1_dp_aware_rank.md`.

- `adapter-method = head_only`: the control for all adapter methods. It uses
  the same frozen ResNet-18 `layer4` with B fixed at zero; only the linear
  head is trained and sent. `run_adapter_suite.py` accepts it, along with
  `--local-epochs` and `--max-records-per-client`.
- Pre-registered sweep engine:
  - `src/lightdp_fl/sweep.py` and `scripts/run_sweep.py`.
  - Specs live in `configs/sweeps/`; the first is `c1_dp_rank.toml`.
  - Staged grids with selection on validation metrics only, confirmation on
    fresh seeds, gating, retries, and reuse of completed runs by
    configuration match.
  - Outputs go to `results/sweeps/<id>/`.
  - The `reuse` policy is `sweep` (resume only, the default) or `code`
    (identical `code_sha256`). A partially failed stage is `incomplete` and
    blocks its dependents.
- Run provenance now records `code_sha256`, a hash of the package source.
  Git revision and dirty state are queried in the package checkout, so
  launchers started outside the repository no longer record `null`.
- `python -m lightdp_fl.simulate`: an in-process Flower simulation launcher
  for machines that block the `flwr` executables.
- Project subagents in `.claude/agents/`: `sweep-designer`,
  `integrity-auditor`, `sweep-operator`, `results-analyst` and
  `literature-scout`. Their hierarchy and decision rights are described in
  `docs/SWEEPS.md`.

- W2, head/adapter clip split: `clip-groups` (`joint` | `head_adapter`) and
  `head-clip-fraction`. `training.clip_client_delta` and
  `group_clip_bounds`; `run_config.json` records the group bounds.
- `head-lr-multiplier` (default 1.0): the head's local learning rate relative
  to the adapter's; W2's learning-rate control.
- Saved records with missing keys now take frozen `config.LEGACY_VALUES`
  (the behaviour before each key existed), not live defaults, in
  `run_config_from_metadata` and `comparable_config`. A missing key with no
  legacy entry raises instead of being filled silently. Today's values are
  unchanged: every legacy entry equals the current default.
- W3, `adapter-seed`: seeds only the frozen LoRA `A` draw (default `-1` =
  the run seed), so `A`-draw variance can be separated from data and
  training-order variance.
- Adapter runs log per-group pre-clip delta norms. `train_rounds.csv` gains
  `mean_preclip_head_norm`, `mean_preclip_adapter_norm` and
  `mean_preclip_adapter_sq_share`; runs without DP also gain
  `mean_preclip_update_norm` and `clients_over_clip`; private runs also gain
  `clip_groups`, `head_clip_fraction`, `clients_head_clipped` and
  `clients_adapter_clipped`. These are unprivatized simulation diagnostics.
- Protocol: `docs/protocols/2026-12_w2_w3_clip_split_adapter_seed.md`;
  sweep specs `configs/sweeps/w2_clip_split.toml` and
  `configs/sweeps/w3_adapter_seed.toml`; W2 gate, W3 analysis and
  W2 control falsifier in `scripts/w2w3_decisions.py`.

### Fixed
- Client progress writes (`progress.write_client_progress`) can no longer
  fail a training round. On Windows, `os.replace` raised `PermissionError`
  while the server monitor was reading the file, which counted as a client
  failure (seen in two C1 regime runs, rejected by run verification). Writes
  are now retried briefly and then skipped. This does not affect metrics.

### Comparability
- The default `rank-policy = energy` reproduces the previous schedule exactly,
  so earlier dynamic runs and tags stay comparable. Controller checkpoints
  written before this change load with zero accumulated noise.
- `PrivateFedAvgStrategy` now requires the privacy `calibration` argument.
- Defaults `clip-groups = joint` and `adapter-seed = -1` reproduce earlier
  runs exactly (same clipping arithmetic, same `A`). Runs that set either
  key are a different configuration and are never reused for, or pooled
  with, earlier runs.

## 1.1.0 — 2026-12-08: parameter-efficient adapters and Dynamic FFA-LoRA

### Added
- `adapter-method` run-config key with `lora`, `ffa_lora`, and
  `dynamic_ffa_lora`. These use LoRA on all ResNet-18 layer4 convolutions
  over cached frozen layer3 activations, plus a linear head
  (`src/lightdp_fl/adapters/`).
- Dynamic FFA-LoRA rank controller (`adapters/rank.py`) and the keys
  `rank-init`, `rank-step`, `rank-min`, `rank-energy-threshold`,
  `rank-freeze-tolerance`, `rank-warmup-rounds`, `rank-update-interval`.
- `ParameterCodec`: explicit download/upload/global layouts, so only
  communicated tensors cross the network, and FFA's `A` never does.
- Per-round communication accounting in `train_rounds.csv` and the
  `rank_schedule.csv` provenance file for dynamic runs.
- `scripts/run_adapter_suite.py`, `configs/adapters/*.toml`, ten-client
  launcher variants `lora`, `ffa_lora`, `dynamic_ffa_lora`, and
  `prepare_data --adapter-features`.
- Documentation: `docs/ARCHITECTURE.md`, `docs/DYNAMIC_FFA_LORA.md`,
  `docs/CONFIGURATION.md`, `docs/REFERENCES.md`, and the draft protocol
  `docs/protocols/2026-12_dynamic_ffa_lora.md`.
- Tests for LoRA math, seeding, frozen BatchNorm, gradient masks, rank
  schedule, codec layouts, in-process federation, resume, and config/pyproject
  agreement.
- `.gitattributes` keeps shell launchers LF on Windows checkouts.

### Changed (redundancy removal)
- `RunConfig.from_mapping` is derived from the dataclass fields instead of a
  hand-maintained copy. `run_config_from_metadata` replaces two duplicated
  metadata-to-config reconstructions (`resume_run.py`,
  `run_network_experiment.py`).
- Shared `experiments.run_suite` replaces duplicated base configs,
  federation-profile selection and verification in `run_main_suite.py` and
  `run_sweeps.py`. Sweeps are now verified run by run as well.
- One seeded minibatch iterator serves plain and clipped local SGD. One
  `_compute_features` serves client and evaluation feature caches.
- Resume compatibility checks use `comparable_config` instead of ad-hoc key
  removals. A newly added key is accepted when it is at its default.
- `train_rounds.csv` writing tolerates rows with different columns (needed
  when resuming pre-1.1 runs).
- Docs reorganized into `docs/analysis/` and `docs/protocols/`; the empty
  `my_terminal_history.txt` was removed.

### Fixed
- `scripts/collect_results.py` no longer fails on records without the legacy
  `learning_rate` key. It also reports best validation accuracy and total
  traffic, and plots adapter runs against cumulative uplink.

### Comparability
- With `adapter-method = "none"` (the default), the model, initialization,
  data split, partitions, local training and aggregation are unchanged.
  Hybrid-CNN runs remain comparable with result-schema-2 runs. Version-3
  records only add columns. Existing feature caches stay valid.
- Adapter runs use a different model and feature stage (`image-size` 64 by
  default). Compare them with each other, not with hybrid-CNN or archived
  notebook results.
- No experiments were run for this release. Validation consisted of unit and
  in-process federation tests plus a local Flower smoke run, which is not a
  research result.
