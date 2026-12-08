# Changelog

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
