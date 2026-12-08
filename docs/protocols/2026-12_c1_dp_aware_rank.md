# Experiment protocol: C1 — DP-aware rank control for Dynamic FFA-LoRA

**Status:** Draft (exploratory pilot section below; the confirmatory grid is not yet run)  
**Owner:** team21 CSE4610  
**Created:** 2026-12-08  
**Code revision:** `969f2b7` plus uncommitted C1 changes (`rank-policy`, `rank-noise-z`,
`privacy.aggregate_noise_variance`); record the commit before confirmatory runs  
**Protocol revision:** v0.1  
**Context:** [research gap analysis, C1](../research/2026-12-08_research_gaps_and_contributions.md)

## Question and hypothesis

- **Research question:** Under client-level DP, does Dynamic FFA-LoRA's rank
  schedule respond to signal or to noise? Does a schedule that knows the noise
  keep the communication savings without losing accuracy?
- **H1.1 (motivating):** with `rank-policy = energy`, accumulated DP noise drives
  every adapted layer to `lora-rank`, and no component freezes once the
  per-column noise energy exceeds the weakest real column's energy.
- **H1.2 (primary):** with `rank-policy = debiased`, the mean trainable rank stays
  at or below `lora-rank / 2`. Validation accuracy stays within one standard
  deviation (across seeds) of fixed-rank FFA-LoRA at the same ε.
- **H1.3 (secondary, later revision):** a signal-to-noise-optimal budget rule
  beats both fixed small and fixed large ranks at small ε.
- **Primary outcome:** cumulative uplink bytes to reach the target validation
  accuracy, with the target fixed before running as 90% of the no-DP FFA-LoRA
  plateau. Also final best validation accuracy, and test accuracy evaluated
  once.
- **Secondary outcomes:**
  - Mean trainable and allocated rank per round.
  - Number of growth and freeze events.
  - `rank_schedule.csv` signal energy against accumulated noise.
- **Type:** H1.1 is exploratory first (pilot), then confirmatory. H1.2 is
  confirmatory.
- **Federated algorithm:** FedAvg local SGD. Private variants clip and noise
  the client delta in the upload layout, and the server uniformly averages the
  protected deltas (`PrivateFedAvgStrategy`).

## Methods

- **Method:** `adapter-method = dynamic_ffa_lora` with `rank-policy ∈ {energy,
  debiased}` and `rank-noise-z = 2`.
- **Baselines (same partition, rounds, optimizer and clients):**
  - `ffa_lora` at a fixed r ∈ {2, 4, 8}.
  - `lora` at r = 8.
  - The no-DP versions of each.
- **Threat model:** client-level (ε, δ = 1e-5) under the project's research
  calibration (`privacy.calibrate`). LightDP masks are simulated and SMPC-DP is
  idealized. Neither is a cryptographic implementation.
- **Rank decisions:** the server makes them from the aggregated, already
  privatized B, the public seeded A, and public mechanism constants. The schedule
  is therefore post-processing and spends no additional budget.
- **Model:** ResNet-18 (torchvision `IMAGENET1K_V1`). conv1–layer3 are frozen
  with cached fp16 activations. LoRA is applied to the five `layer4`
  convolutions, followed by a linear head. BatchNorm is frozen, and images are
  64 px.
- **Data:** CIFAR-10, plus CIFAR-100 in the second phase. The validation split
  is the training-derived 10%. The test split is evaluated once, at the
  validation-selected checkpoint.
- **Partitions:** IID and Dirichlet α ∈ {0.1, 0.5}.
- **Training:**
  - 1 local epoch, batch size 32, SGD with learning rate 0.01 and momentum 0.9.
  - `client-update-clip = 1.0`.
  - `fraction-fit = 1.0`, with straggler simulation on.

## Noise regime (derived, not measured)

`privacy.aggregate_noise_variance` gives the per-coordinate variance σ² of the
averaged update. These values come from the calibration code, with all clients
active:

| N, Cmax, Smax, ε, rounds | vanilla σ² | SMPC σ² | LightDP σ² | SMPC noise norm over the dynamic r = 2 payload (10,250 coords) |
|---|---|---|---|---|
| 10, 1, 1, 8, 20 | 3.8 | 0.48 | 0.72 | about 70 |
| 50, 10, 10, 6, 30 | 1.9 | 0.064 | 0.16 | about 26 |
| 100, 10, 10, 8, 30 | 0.57 | 0.0071 | 0.021 | about 8.6 |

The clipped signal per round has norm at most `client-update-clip = 1`. At
meaningful ε, every configuration this repository can simulate is therefore
noise-dominated per round. This is consistent with gap G2 in the analysis: the
upload dimension, not just ε, decides whether DP training works. Consequences
for the plan:

1. H1.1 can be tested at any noise level, because it concerns the controller's
   response to σ².
2. H1.2 needs a regime where the model still learns. Use a **noise-level
   sweep**, varying ε as a knob and reporting σ². Values with ε ≫ 10 are
   reported as noise levels and **not** as privacy guarantees.
3. A follow-up (C1b) should study `client-update-clip` together with the
   learning rate. The noise is calibrated to the clip bound, not to the size of
   the update.

## Planned runs

### Exploratory pilot (this laptop, CPU; not confirmatory evidence)

| Cells | Method | Key config | Rounds |
|---|---|---|---:|
| 2 policies × {no_dp; smpc_dp at ε = 1e5, 1e4, 1e3, 8} = 10 runs | `dynamic_ffa_lora` | N = 10, Cmax = Smax = 1, 256 records/client, IID, seed 2026, lora-rank 8, rank-init 2 | 16 |

Run ID prefix: `20261208T_c1_c1pilot_*`. The pilot driver is a scratch script
that calls `flwr.simulation.run_simulation_from_cli`, because this machine
blocks the `flwr` executable (see the Windows App Control note in the team
documentation). The run configuration is fully recorded in each run's
`run_config.json`.

### Confirmatory grid (lab RTX 3090; to be approved before running)

- **Methods:**
  - `dynamic_ffa_lora` × {energy, debiased}.
  - `ffa_lora` at r ∈ {2, 4, 8}.
  - `lora` at r = 8.
- **Mechanisms:** {no_dp, smpc_dp, lightdp}. Add vanilla_dp only for H1.1.
- **Privacy level:** ε ∈ {4, 8}, plus a noise-level sweep. The sweep matches
  σ² to ε ∈ {1e3, 1e4} (reported as noise levels).
- **Clients:** N = 100, with Cmax = Smax = 10.
- **Seeds:** 2026–2030 (5 seeds).
- **Rounds:** 30 for CIFAR-10. Repeat the most informative two noise levels on
  CIFAR-100.
- **Hyperparameter rule:** `rank-noise-z` ∈ {1, 2, 3} and
  `rank-energy-threshold` ∈ {0.9, 0.95} are selected on validation data of
  seed 2026 only, then frozen for seeds 2027–2030.
- **Failure rule:** a failed or interrupted run is rerun with `--replace` under
  a new tag. It is never edited, and failures are listed in the results.
- **Budget [est]:** minutes per ResNet-adapter run on the 3090. Measure 2
  rounds first and record the seconds per round here.

## Analysis plan

- **Statistics:** mean ± std across 5 seeds, with a 95% t-interval.
  Comparisons are paired by seed (same partition) with a Wilcoxon signed-rank
  test. Holm correction applies across mechanisms × ε.
- **Figures:**
  1. Accumulated noise energy against debiased signal energy per column over
     rounds.
  2. Trainable rank over rounds for each policy.
  3. Accuracy against cumulative uplink (a Pareto plot).
- **Table:** bytes-to-target, final validation accuracy, test accuracy, mean
  trainable rank, and the number of growth and freeze events.

## Results and deviations

*Pilot results are appended below when the runs finish. They are exploratory,
from a single seed on a CPU laptop with 256 records per client. They test only
the direction of H1.1 and of the `debiased` policy's behaviour; they do not test
accuracy claims.*

### Pilot P0 — 2026-12-08 (exploratory; single seed; CPU laptop)

**Run IDs:** `results/experiments/<machine-id>/20261208T_c1_c1pilot_{nodp,smpc_eps100000,smpc_eps10000,smpc_eps1000,smpc_eps8}_{energy,debiased}`.
These were measured by the code in the working tree at `969f2b7` plus the
uncommitted C1 changes.

**Setup:**

- 10 clients with 256 records each, IID, seed 2026, 16 rounds.
- `lora-rank = 8`, `rank-init = 2`.
- Five adapted `layer4` convolutions, so the maximum total rank is 40.
- SMPC-DP (idealized) with Cmax = Smax = 1.
- ε = 1e5, 1e4 and 1e3 are noise levels only, **not meaningful privacy**.

All 10 runs exited normally. The table values are copied from each run's
`train_rounds.csv` and `final_metrics.json`:

| Noise level (σ² per coordinate) | Policy | Final trainable rank per layer | Mean trainable rank (of 40) | Cumulative uplink (MB) | Selected val acc (%) | Test acc (%) |
|---|---|---|---:|---:|---:|---:|
| no DP (0) | energy | 6,6,6,8,6 | 23.4 | 10.94 | 70.98 | 69.88 |
| no DP (0) | debiased | 6,6,6,8,6 | 23.4 | 10.94 | 70.98 | 69.88 |
| ε=1e5 (4.5e-6) | energy | 8,8,8,8,8 | 30.6 | 12.66 | 70.52 | 69.85 |
| ε=1e5 (4.5e-6) | debiased | 1,1,1,1,1 | 6.6 | 5.21 | 70.60 | 69.73 |
| ε=1e4 (4.8e-5) | energy | 8,8,8,8,8 | 30.6 | 12.66 | 68.46 | 67.51 |
| ε=1e4 (4.8e-5) | debiased | 1,1,1,1,1 | 6.6 | 5.21 | 68.36 | 68.31 |
| ε=1e3 (5.5e-4) | energy | 8,8,8,8,8 | 30.6 | 12.66 | 60.66 | 59.98 |
| ε=1e3 (5.5e-4) | debiased | 1,1,1,1,1 | 6.6 | 5.21 | 61.02 | 61.37 |
| ε=8 (0.42) | energy | 8,8,8,8,8 | 30.6 | 12.66 | 12.70 | 12.17 (test loss 630.5) |
| ε=8 (0.42) | debiased | 1,1,1,1,1 | 6.6 | 5.21 | 12.08 (round 0) | 12.29 (test loss 2.63) |

**What the pilot shows** (single seed; treat as direction, not evidence):

1. **Without noise the policies are identical.** The two no-DP runs match in
   every logged value. This is the designed reduction of the debiased policy
   to the energy policy.
2. **H1.1 direction: supported.** At every noise level, including the
   smallest (σ² = 4.5e-6), the energy policy grew every layer at every update
   round (3, 5 and 7) to rank 8 and froze nothing. It also used more uplink
   than without DP (12.66 MB against 10.94 MB).
3. **Debiased policy: 59% less uplink, no accuracy loss seen.** It kept
   allocation at 2 and froze to `rank-min = 1` per layer, using 5.21 MB, 41%
   of the energy policy's uplink. The validation and test accuracy differences
   between policies at each noise level were 1.4 points or less. With one seed
   that is not a demonstrated equivalence.
4. **At ε = 8 neither policy learns.** This matches the derived noise
   regime. The energy model's test loss diverged to 630. The debiased model
   stayed near its initial loss because it stopped adding noise to `B`.
5. **The noise-regime explanation.** `rank_schedule.csv` shows that even at
   σ² = 4.5e-6, the per-column noise energy (C_out·σ² ≈ 2e-3 per round)
   exceeds the no-DP column energies of the `B` signal. For example,
   layer4.0.conv1 has raw importance about 0.005–0.02 without DP and 0.026 at
   round 1 with DP. The debiased policy therefore correctly finds no
   detectable `B` signal.

**Confound that blocks any H1.2 claim.** In this pilot the adapters may barely
matter. Without DP, the `B` columns stay small, and accuracy at rank 1
trainable is about equal to accuracy at rank 6–8. The pilot cannot separate
"the debiased policy correctly prunes useless rank" from "rank is irrelevant
in this short, small-data regime". Before the confirmatory grid:

- **Add a head-only control** (`B` frozen at zero). This needs a new adapter
  option, not yet implemented.
- **Find a regime where `B` carries signal without DP.** Candidates are more
  records per client, more local epochs, a learning rate tuned for `B`, and
  CIFAR-100. Confirm it by FFA-LoRA r = 8 beating head-only by a margin
  larger than the seed spread.
- **Add the noise-level sweep** in that regime.

**Modelling assumption to test.** The debiased policy treats accumulated noise
as undamped (a random walk). Local training may partly pull noisy `B` back,
which would make the policy conservative. Compare the logged
`accumulated_noise_variance` with a direct estimate from a run with fixed
`B`.

**Deviations from the plan:** none. The pilot ran on a CPU laptop, not on the
RTX 3090.

**Reproduction:** the pilot used the scratch driver described above with the
run configuration recorded in each `run_config.json`. On a machine where
`flwr` runs, an equivalent command per cell is:

    flwr run . local-simulation-suite --run-config "adapter-method='dynamic_ffa_lora' image-size=64 lora-rank=8 rank-init=2 num-clients=10 max-colluders=1 max-stragglers=1 max-records-per-client=256 num-server-rounds=16 method='smpc_dp' epsilon=10000.0 rank-policy='debiased'"

That command needs a 10-client federation profile. The `local-simulation-suite`
profile in `pyproject.toml` has 50 supernodes, so use
`flower-simulation --num-supernodes 10` or add a profile.

### Automated sweep `c1_dp_rank_v1` (pre-registered 2026-12-08; CPU laptop; exploratory)

The follow-up to P0 is pre-registered in
[`configs/sweeps/c1_dp_rank.toml`](../../configs/sweeps/c1_dp_rank.toml) and
runs unattended through `scripts/run_sweep.py --sweep-run-id
20261208T_c1_dp_rank_v1` (see [SWEEPS.md](../SWEEPS.md)). Results go to
`results/sweeps/20261208T_c1_dp_rank_v1/`. Everything here is **exploratory**:
10 clients on a CPU and 2–3 seeds. An engine status of `confirmed` means the
pre-registered gate passed. It is not a confirmatory finding.

**Stages:**

1. **`regime`** (seed 2029, no DP). Compare `head_only` with `ffa_lora` at
   r = 8 over records per client ∈ {256, 1024}, learning rate ∈ {0.01, 0.05}
   and local epochs ∈ {1, 3}. Select the group with the largest validation
   gap (FFA-LoRA − head-only), requiring at least 2.0 pp. Gaps within
   0.5 pp count as ties, broken by lower compute (records × epochs).
2. **`confirm`** (seeds 2027 and 2028). The selected group must show a gap of
   at least 1.0 pp on **every** fresh seed.
3. **`noise`** (seeds 2027 and 2028; runs only if `confirm` passed). Compare
   {head_only, ffa_lora, dynamic/energy, dynamic/debiased} at no DP and at
   SMPC-DP ε ∈ {1e5, 1e4, 1e3}, which are noise levels only.

**Rules:**

- **Reuse:** only this sweep's own runs (`reuse = "sweep"`). A stage with any
  failed cell is `incomplete` and blocks its dependents.

**Threshold rationale (derived, not measured):**

- **Validation set size:** 5,000 images (the 10% hold-out).
  - At about 70% accuracy, one evaluation's binomial standard error is
    √(0.7·0.3/5000) ≈ 0.65 pp.
  - The difference between two independent evaluations has a standard error
    of about 0.92 pp.
  - Paired evaluation on the same images has a smaller standard error, so
    0.92 pp is conservative for evaluation noise. Training-seed variance has
    not been measured and is not included.
- **Selection bar, 2.0 pp:** about 2.2 standard errors, so each group has a
  one-sided false-selection probability of roughly 1.5% from evaluation noise
  alone. Across the 8 groups that is at most about 12%, which is why
  confirmation follows.
- **Confirmation bar, 1.0 pp on each of two fresh seeds:** each seed has a
  false-pass probability of about 14%. Requiring both gives about 2% if the
  seeds are independent. The per-seed bar is lower than the selection bar
  because it is a joint test on new data, not a maximum over 8 groups.
- **Tie tolerance, 0.5 pp:** below one evaluation's standard error, so such
  differences are not distinguishable. The cheaper group is preferred.
- **Selection bias:** `selected_validation_accuracy` is the best
  validation accuracy across rounds, so it is biased upward for both arms.
  The gap partly cancels this bias.

**Pre-registered interpretation:**

- The primary C1 outcome is the rank-policy comparison inside `noise`. The
  no-DP head-only/FFA-LoRA cells at seeds 2027 and 2028 there are the same
  runs as `confirm`, so their gap is conditioned on passing the gate
  (≥ 1.0 pp by construction). It is not an independent estimate of the
  adapters' benefit.

- If `regime` ends with `no_eligible_group`, this CPU-feasible grid shows no
  regime where B adds ≥ 2 pp over head-only. H1.2 then moves to the RTX 3090
  regime grid (more data and local steps, CIFAR-100), and the noise stage does
  not run.
- If `confirm` fails, the same applies.

**Deviations and disclosures, recorded before launch:**

1. **Manual regime search (exploratory P1).** Before this spec existed, a
   manual regime search ran with seed 2026 (`20261208T_c1_regime_*`), and its
   results were inspected.
   - Validation gaps seen before the thresholds were revised: +0.08 pp
     (256 records, lr 0.01, 1 epoch), −1.46 pp (lr 0.05, 1 epoch) and
     −1.40 pp (lr 0.05, 3 epochs).
   - Test accuracies of those cells were also visible in a dry-run report.
2. **Integrity audit BLOCK.** The first version of this spec (min-gap 1.0,
   confirm 0.5, selection seed 2026, reuse by configuration) was blocked by
   the integrity audit before launch. It never ran.
3. **Revision.** The thresholds were raised and the selection seed moved to
   the unseen 2029. Reuse was limited to the sweep's own runs, so no
   inspected run enters any decision. The thresholds were revised *after*
   seeing the small early gaps. Raising them makes a `no_eligible_group`
   outcome more likely, not less.
4. **Code changes before launch.** Runs before 2026-12-08 ~16:30 UTC
   recorded `git_revision: null`, because the simulation launcher ran outside
   the checkout. Server provenance now queries Git in the package checkout
   and records `code_sha256`, a hash of the package source.
5. **Progress-file fix.** The fix that stops progress writes from failing a
   client's round landed before launch. That it does not affect metrics is
   inferred from the code (it changes only diagnostic files), not measured.

**Result (run 2026-12-08, `20261208T_c1_dp_rank_v1`; exploratory, single
seed 2029, no DP).**

- All 16 `regime` cells completed on the first attempt under one code
  fingerprint (`code_sha256` 28f5519d…, dirty worktree recorded).
- `regime` ended **`no_eligible_group`**, so `confirm` and `noise` were
  skipped, as pre-registered.
- Validation gaps, FFA-LoRA r = 8 − head-only, in pp
  (`selected_validation_accuracy`) [measured]:

  | Records | lr | Epochs | FFA-LoRA | Head-only | Gap |
  | ---: | ---: | ---: | ---: | ---: | ---: |
  | 256 | 0.01 | 1 | 71.32 | 70.94 | +0.38 |
  | 256 | 0.01 | 3 | 72.26 | 71.80 | +0.46 |
  | 256 | 0.05 | 1 | 69.82 | 70.38 | −0.56 |
  | 256 | 0.05 | 3 | 71.16 | 71.64 | −0.48 |
  | 1024 | 0.01 | 1 | 74.74 | 74.68 | +0.06 |
  | 1024 | 0.01 | 3 | 75.58 | 75.26 | +0.32 |
  | 1024 | 0.05 | 1 | 73.58 | 74.64 | −1.06 |
  | 1024 | 0.05 | 3 | 76.50 | 75.24 | +1.26 |

- The largest gap, +1.26 pp, is below the 2.0 pp bar and about 1.4 times the
  0.92 pp evaluation-noise SE of a two-model difference [derived]. Six of the
  eight gaps are within ±1 pp. FFA-LoRA trails in three cells, all at
  lr 0.05.
- FFA-LoRA uploads 16.39 MB per run against 3.28 MB for head-only, about
  5.0× [measured].
- **Rounds budget [measured].** FFA-LoRA's selected (best-validation) round
  was 15 or 16 in 6 of 8 cells, and its final round tied its best in 3.
  Head-only peaked at rounds 5–13 (median 9) and then declined. 16 rounds
  may therefore under-train FFA-LoRA relative to head-only [inferred].
  Rounds were never varied, so this is a confound of the screen, not a
  finding about `B`.
- **Power [derived].** With one seed per cell, a gap's evaluation-noise SE
  is about 0.92 pp. The expected maximum of 8 null gaps is then about
  +1.3 pp, so the observed +1.26 pp is consistent with no effect. A true
  2.0 pp gap would pass the 2.0 pp bar only about half the time.
- The best cell (1,024 records, lr 0.05, 3 epochs) also had the largest gap
  in the seen P1 runs (seed 2026), +1.84 pp. The other P1 gaps were at most
  +0.12 pp. Two seeds pointing the same way is not evidence of an effect at
  this precision.

**Interpretation (as pre-registered).**

- On seed 2029, this CPU-feasible grid shows no regime where `B` adds
  ≥ 2 pp over a head-only control.
- H1.2 (the rank-policy comparison under noise) moves to the RTX 3090 grid,
  and the noise stage did not run.
- No claim about rank policies under DP follows from this sweep. Gating the
  noise stage on an FFA-LoRA − head-only gap ≥ 2 pp, rather than on `B`
  carrying signal above the noise, left H1.2 untested. Changing that gate
  needs a new spec id and a dated revision that says the change was
  informed by this outcome.
- Do not lower the 2.0 pp bar after the fact. Do not pool P1 (seen) with
  this sweep. Do not cite test-split gaps.
- **Provenance.** All 16 cells ran at `git_revision` 969f2b7 with a dirty
  worktree, `code_sha256` 28f5519d…. That source tree was later committed
  together with the W2/W3 change (commit fbe1f96), so no commit contains
  exactly the code these cells ran. Its fingerprint is recorded in every
  `run_config.json`. To rebuild it, take fbe1f96 and revert the W2/W3 and
  later package changes, then check the result against `code_sha256`
  28f5519d…. This has not been done.
- Downstream: the W2/W3 protocol
  ([2026-12_w2_w3_clip_split_adapter_seed.md](2026-12_w2_w3_clip_split_adapter_seed.md))
  fixed its regime earlier, from P1 norms. That regime coincides with this
  best cell. Its `head_only` anchor re-measures
  the `B` gain with 3 run seeds × 10 adapter seeds, and W2 is gated on that
  gain being ≥ 1.0 pp.
