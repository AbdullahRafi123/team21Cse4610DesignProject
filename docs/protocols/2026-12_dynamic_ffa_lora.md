# Experiment protocol: 2026-12_dynamic_ffa_lora

**Status:** Draft. Fill in the owner and approve before any confirmatory run.
**Owner:** CSE4610 Team 21 (to be assigned)
**Created:** 2026-12-08
**Code revision:** to be recorded when approved (record the commit hash)
**Protocol revision:** this file's Git history

## Question and hypothesis

- Research question: Can a server-side rank schedule inside FFA-LoRA's
  frozen-`A` framework reduce federated communication without reducing
  accuracy or slowing convergence, compared with FFA-LoRA and standard LoRA?
- Primary hypothesis (H1): At equal maximum rank, `dynamic_ffa_lora` needs
  fewer cumulative uplink bytes than `ffa_lora` to reach the target
  validation accuracy *T*. *T* is fixed before the confirmatory runs, for
  example 95% of the best `ffa_lora` pilot accuracy.
- Secondary hypotheses: (H2) final test accuracy of `dynamic_ffa_lora` is
  within a non-inferiority margin of `ffa_lora`, with the margin fixed
  before the runs; (H3) `ffa_lora` reaches *T* in fewer or equal rounds than
  `lora` under Dirichlet non-IID data, as claimed by Sun et al. (2024).
- Primary outcome and unit: cumulative uplink payload bytes until the first
  round with validation accuracy ≥ *T*, per run (`train_rounds.csv` joined
  with `history.csv`).
- Secondary outcomes: rounds-to-*T*; total uplink and downlink bytes over all
  rounds; final test accuracy (`final_metrics.json`); per-layer rank
  trajectories (`rank_schedule.csv`).
- Confirmatory or exploratory: confirmatory after the pilot below; the
  pilot is exploratory.
- Federated algorithm: FedAvg (example-weighted) with one local epoch of SGD.
  Only adapter and head parameters are communicated; see
  [DYNAMIC_FFA_LORA.md](../DYNAMIC_FFA_LORA.md).

## Methods

- Methods: `lora`, `ffa_lora`, `dynamic_ffa_lora` (`adapter-method`).
- Baseline parity: same frozen ResNet-18 (ImageNet weights) up to layer3,
  LoRA on all five layer4 convolutions, `lora-rank` = 8 (maximum for the
  dynamic method), `lora-alpha` = 16, same head, data, rounds, optimizer and
  clients.
- Dynamic settings: `rank-init` 2, `rank-step` 2, `rank-min` 1,
  `rank-energy-threshold` 0.95, `rank-freeze-tolerance` 0.05,
  `rank-warmup-rounds` 3, `rank-update-interval` 2 (defaults, not yet tuned).
- Threat model: none for the primary study (`method = no_dp`). A DP
  extension at ε = 6 is a separate, later protocol.
- Dataset: CIFAR-10 (Krizhevsky 2009). 10% class-stratified validation
  holdout from training data (seeded); test split evaluated once on the
  validation-selected checkpoint.
- Partitions: IID and Dirichlet α = 0.5, 50 clients; `image-size` 64; flip
  augmentation via cached views.
- Training: 30 rounds, `fraction-fit` 1.0, 1 local epoch, batch 32, SGD
  lr 0.01, momentum 0.9 (the learning rate is chosen in the pilot).

## Planned runs

| Run ID / seed | Method | Key config | Planned rounds | Status |
|---|---|---|---:|---|
| pilot, seed 2026 | all three | IID; lr ∈ {0.01, 0.05} | 30 | not started |
| seeds 2026–2028 | all three | IID | 30 | not started |
| seeds 2026–2028 | all three | Dirichlet α = 0.5 | 30 | not started |

Command per partition, for example:
`python scripts/run_adapter_suite.py --seeds 2026 2027 2028 --rounds 30 --partition-method dirichlet --gpu`

- Independent seeds: 3 per method and partition, fixed in advance. The seed
  changes the partition, validation split, `A`, head initialization and
  shuffling.
- Tuning budget: only the pilot learning-rate grid, applied identically to
  all methods, and selected on validation accuracy.
- Exclusion and failure rules: report every run. A run that fails
  `verify_completed_run` is rerun with a new tag, and the failure is recorded.
- Compute: record from `run_config.json` (hardware, CUDA, dependencies).

## Analysis plan

- Per method: mean ± 95% t-interval across seeds for each outcome.
- Paired comparisons by seed (same partition): `dynamic_ffa_lora` vs
  `ffa_lora`, `ffa_lora` vs `lora`. Report the paired differences and their
  intervals; with 3 seeds, emphasize effect sizes over p-values.
- Multiple comparisons: two primary contrasts per partition; Holm correction
  if tests are reported.
- Figures: `results/summary/adapter_accuracy_vs_rounds_and_uplink.png`; rank
  trajectories per layer from `rank_schedule.csv`.

## Results and deviations

To be completed after the runs. Record run IDs, deviations, null or negative
results, and the exact reproduction commands.
