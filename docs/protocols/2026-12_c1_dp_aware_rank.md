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
  gain being ≥ 1.0 pp. (The gate passed, but the user dropped W2 on
  2026-12-09 after the power calculation; see that protocol's decision
  note.)

### C1 v2 — second CPU sweep (DRAFT, 2026-12-08; not pre-registered yet)

> **Superseded as a whole (user decision, 2026-12-09, relayed by the QA
> session).** v2 will not be launched. Only its noise-accumulation subset
> runs, as the exploratory *C1 noise probe* below. The next C1 spec is
> *C1 v3* (N ≈ 1000), also below. v2 is kept as a design record; its audit
> fixes and the clipping caveat carry over to v3.

**Status: draft.** It becomes pre-registered only when all three hold:

1. the `confirm` bar in
   [`configs/sweeps/c1_dp_rank_v2.toml`](../../configs/sweeps/c1_dp_rank_v2.toml)
   is filled by the formula below;
2. the integrity audit approves;
3. the user approves the CPU budget.

No v2 run exists. This is a new sweep id (`c1_dp_rank_v2`), not a rerun of
v1. Its design was informed by the v1 outcome, which is disclosed here as
required above.

**Why (each item answers a documented weakness of v1):**

| v1 weakness | v2 change |
| --- | --- |
| FFA-LoRA still improving at round 15–16 (rounds-budget confound) | 32 rounds |
| One seed per screening cell; best gap within noise | 2 seeds per cell (2060, 2061) |
| Grid reused from the seen P1 search | Records ∈ {1024, 2048}, lr ∈ {0.05, 0.1}, 3 local epochs |
| Noise stage gated on an FFA − head-only accuracy gap, so H1.2 went untested | The noise stage always runs, in the regime with the largest `B` gain. Each noise level counts as informative only if `B` carries signal above that level's noise, judged from no-DP `B` |
| No comparison at equal upload | FFA-LoRA accuracy at head-only's total uplink is reported |

**Stages** (simulation, CPU, 10 clients, 32 rounds, 64 px, IID):

1. **`regime`** (no DP, seeds 2060–2061): `head_only` vs `ffa_lora` r = 8
   over 4 cells. It always selects the cell with the largest mean gap
   (`min-gap = −1000`). This is a **selection, not a test**. Ties within
   0.5 pp go to fewer records.
2. **`confirm`** (seeds 2062–2063): the selected cell's `B` gain on fresh
   seeds, using the mean gap. Its bar is fixed before launch as
   `max(1.0, 1.645·σ_run)`, rounded up to 0.1 pp, where `σ_run` is the
   run-to-run SD of FFA r = 8 `selected_validation_accuracy` measured by W3.
   - **Source (pinned).** `results/sweeps/20261209T_w3_adapter_seed_v1_rerun1c/w3_decision.json`,
     `variants.ffa_lora_r8.sigma2_estimates_truncated`, with
     `σ_run = √(a + d + e)` (pp).
   - **Recording.** The computed bar, `σ_run` and the SHA-256 of that file
     go into a dated revision line in this section, in the same commit that
     writes the bar into the spec.
   - **Fallback.** If that file does not exist, or its `status` is not
     `ran`, the bar is 2.0 pp. Record this the same way.
   - **Statistics [derived; approximations].** The SE of a 2-seed mean gap
     is about `σ_run`: each seed's gap combines an FFA and a head-only run,
     and pairing by seed removes the shared run-seed term. This makes the
     bar conservative. So the bar is roughly a one-sided 5% test under a
     normal approximation, with `σ` estimated externally from a 16-round
     regime (W3), which makes it a proxy at 32 rounds.
   - **Minimum detectable gain** at 80% power is about
     `(1.645 + 0.84)·σ_run ≈ 2.5·σ_run` [derived].
   - `confirm` reports a result; it gates nothing.
3. **`noise`** (seeds 2062–2063, the selected cell): `head_only`,
   `ffa_lora` r = 8, `dynamic_ffa_lora` energy and debiased × {no DP,
   SMPC-DP ε = 1e5, 1e4, 1e3}. All ε here are noise levels, not meaningful
   privacy. The no-DP `head_only` and `ffa_lora` cells are the `confirm`
   runs.

**Noise ladder [measured + derived].**

- At 32 rounds, the accumulated per-column noise threshold
  `N·(1 + z√(2/C_out))`, with `C_out = 512` and `z = 2`, is about 0.16
  (ε = 1e5), 1.65 (1e4) and 19 (1e3) [derived from
  `privacy.aggregate_noise_variance`].
- In v1's best cell (no DP, seed 2029, 16 rounds), the five layers' largest
  final `B` column energies were 12.7, 4.9, 30.0, 20.4 and 6.2 [measured,
  `final_model.pt`]. *(2026-12-09: `final_model.pt` is the
  validation-selected model, not necessarily round 16. These energies are
  from that run's selected round. They were used only to design v2, which
  was never run.)*
- So the ladder should run from "`B` well above noise" to about the boundary,
  where 2 of 5 layers stay above.

**Analysis (fixed now; `scripts/c1v2_decisions.py`).**

- **Informative noise level.** A level is informative only if, for both
  noise seeds, at least 3 of the 5 layers in the no-DP FFA-LoRA r = 8 run
  have a final `B` column with squared norm above that level's threshold.
  - The threshold uses `σ²_r` logged in the debiased run's
    `rank_schedule.csv` at that level and seed.
  - This uses no-DP `B` and the debiased policy's own detection margin,
    without using the policy's decisions. That avoids circularity.
  - It is a proxy, because `B` under DP differs from no-DP `B`.
  - **Known optimistic bias (QA, 2026-12-09; verified in code).** `no_dp`
    runs skip client-update clipping (`client_app.py`: protection runs
    only when `method != "no_dp"`). Under DP, each client's whole upload
    delta is clipped to norm ≤ `client-update-clip` = 1. In one W3 run
    (no DP, FFA r8, `as101`/`s2040`), the mean pre-clip update norm was
    4.58 in round 1 [measured, `train_rounds.csv`]. So no-DP `B` energies
    overstate the signal that survives clipping, and this rule can call a
    level informative when it is not.
  - **Open fix, before pre-registration:** take the signal from a
    clip-only arm instead, meaning SMPC-DP at an ε so large that the noise
    is negligible, labelled clip-only. This waits on the user's choice
    between v2 and the N ≈ 1000 direction.
- **Primary outcome (C1's, kept).** For every run: cumulative uplink bytes
  at the first round whose validation accuracy reaches 90% of the same
  seed's no-DP FFA-LoRA r = 8 selected accuracy. If the run never reaches
  it, report "not reached". `summary` reports this at every level.
- **H1.2, descriptive only** (2 seeds; exploratory). At each informative
  level, report for debiased − energy and debiased − FFA r = 8:
  - mean per-layer trainable rank;
  - cumulative uplink and bytes to target;
  - selected and final validation accuracy;
  - paired differences by seed.

  `summary` computes H1.2's direction at each informative level. It counts
  as supported only if both conditions hold on every seed:
  - **rank:** the mean over rounds 1–32 (warm-up included) of
    `rank_trainable_total / 5` is at most `lora-rank / 2` = 4;
  - **accuracy:** debiased − FFA r = 8 selected validation accuracy
    ≥ −1.0 pp (one-sided).

  With 2 seeds this is a direction, not evidence. The confirmatory test
  stays on the 3090 grid.
  - *Deviation from H1.2 as written,* which says "within one SD across
    seeds". With 2 seeds an SD is not a usable margin, so v2 uses a fixed
    1.0 pp.
- **Byte-matched (no DP).** Let `k` be the first round at which
  FFA-LoRA's cumulative uplink reaches head-only's 32-round total. Report:
  - FFA-LoRA's accuracy at round `k`;
  - FFA-LoRA's best accuracy over rounds ≤ `k`;
  - head-only's selected (best over all rounds) and final accuracy.

  Only FFA-LoRA's best over rounds ≤ `k` against head-only's selected
  accuracy compares best with best.
- **Not used for any decision:** test accuracy, and anything from v1 or P1.
  The exception is design: v1's final `B` energies set the noise ladder
  (above).
- **Records to keep.** `informative` reads the no-DP FFA-LoRA
  `checkpoints/final_model.pt`. Checkpoints are Git-ignored, so keep them
  locally until the analysis is done. `c1v2_informative.json`, which
  `summary` requires, keeps every per-layer energy and threshold.
  *(2026-12-09: `final_model.pt` is the validation-selected model, while
  the threshold sums noise over all rounds. If v2 is ever revived,
  `scripts/c1v2_decisions.py informative` must first read the round-T
  server checkpoint, as the corrected noise-probe script does. v2 has
  produced no outputs.)*

**Pre-registered interpretation.**

- **`confirm` passes:** the selected regime's `B` gain reaches the bar on
  fresh seeds. FFA-LoRA's adapters add accuracy over head-only in this
  regime. This is one regime, the best of 4 screened, not the CPU setting
  in general. H1.2's direction is reported at the informative levels.
- **`confirm` fails:** no `B` gain at or above the bar was detected in the
  best of 4 screened cells. Gains below about `2.5·σ_run` (the minimum
  detectable effect above) are not excluded. H1.2 results at informative
  levels are still reported, because rank control can matter for bytes
  even when accuracy does not. Do not claim "adapters are not needed". W1
  in the second-wave screen may cite this only as "no gain detected at
  this scale".
- **No informative noise level:** H1.2 is untestable at this scale; report
  that.
- **Informative levels exist:** report H1.2's direction per level as above.

**Context observation (v1 data, measured, single seed; not a v2 result).**
In v1's best cell, FFA-LoRA reached 72.74% validation accuracy when its
cumulative uplink first reached head-only's 16-round total of 3.28 MB
(round 4, 4.10 MB).
FFA-LoRA's best accuracy through round 4 was the same 72.74%.
Head-only's selected accuracy was 75.24% (round 5), and its final
(round-16) accuracy was 74.26%. In that run, head-only was ahead at equal
bytes under both the best-with-best and the best-with-final comparison.

**Budget [estimate].** 48 new runs: 16 `regime`, 4 `confirm` and 28 new
`noise`. That is about 7 min per run at 1,024 records and 14 min at 2,048,
so about 6.5–10 h on this CPU, depending on the selected cell.

**Memory precondition.** W3 lost cells to out-of-memory at 1,024 records
(W2/W3 protocol, Deviation 4). Before launch:
- run a 2-round memory smoke test at 2,048 records and lr 0.1 with
  `--num-cpus 4` and `OMP_NUM_THREADS=1`. It is a smoke test, not a result;
- launch v2 with those same runtime settings.

**Out of scope for v2, kept for the 3090 grid:** CIFAR-100 (the code supports
only CIFAR-10 and local `.npz` files), 128 px images, N = 100 clients, and
real ε.

### C1 noise probe (EXPLORATORY; drafted 2026-12-09; runs after W3)

**Purpose.** The debiased `RankController` sums per-round noise variance, so
it assumes DP noise in the aggregated `B` grows linearly in rounds. Local
training might instead contract the noise to a stationary level, roughly
`σ²/(1−ρ²)`. That could hold in curved directions and fail in flat ones. The
answer decides whether N2 needs a noise-memory factor, which would be a later
`src/` change. This is a diagnostic, not evidence for any hypothesis.

**Spec.** [`configs/sweeps/c1_noise_probe.toml`](../../configs/sweeps/c1_noise_probe.toml),
id `c1_noise_probe_v1`. The regime is fixed and nothing is selected: N = 10,
1,024 records, lr 0.05, 3 local epochs, 64 px, 32 rounds, seeds 2070–2071
(unused before).

| Arm | Spec | Status |
| --- | --- | --- |
| FFA-LoRA r = 8, SMPC-DP ε = 1e4 | `c1_noise_probe.toml` | agreed subset of v2 |
| Dynamic FFA-LoRA, debiased, SMPC-DP ε = 1e4 | `c1_noise_probe.toml` | agreed subset of v2 |
| FFA-LoRA r = 8, SMPC-DP ε = 1e9 (**clip-only**) | `c1_noise_probe_ext.toml` | approved by the user 2026-12-09 |
| FFA-LoRA r = 8, SMPC-DP ε = 1e3 | `c1_noise_probe_ext.toml` | approved by the user 2026-12-09 |

All ε here are noise levels, not privacy.
- **Noise sizes [derived], as accumulated per-column noise over 32 rounds
  (`C_out · Σσ²`, with `C_out` = 512):**
  - ε = 1e9: about 1.3e-5, so that arm is clipped but effectively
    noiseless;
  - ε = 1e4: about 1.4;
  - ε = 1e3: about 16, where noise should dominate trajectory divergence.
- **Why clip-only and not no-DP.** No-DP runs skip client clipping, so they
  are not a valid signal reference.

**Measurement (fixed now; [`scripts/c1_noise_probe_analysis.py`](../../scripts/c1_noise_probe_analysis.py)).**
- Static FFA-LoRA logs no per-round `B`, so the probe uses final `B`, from
  `checkpoints/final_model.pt`, at round 32. Keep these checkpoints until the
  analysis is done. *(Corrected 2026-12-09: `final_model.pt` is the
  validation-selected model, not round 32. The round-32 `B` is in
  `fedavg_server_checkpoint.pt`. See the correction note after the
  matched-step result.)*
- For each noise level ε ∈ {1e4, 1e3}, seed, layer (5) and column (8),
  with `N_ε = C_out · Σ_r σ²_r`, where `σ²_r` comes from
  `privacy.aggregate_noise_variance` for the active-client count of each
  round:
  - `R = (‖b_ε‖² − ‖b_clip‖²) / N_ε`, the energy excess;
  - `R_vec = ‖b_ε − b_clip‖² / N_ε`. The same seed gives the same frozen `A`
    and data order, so the columns are paired.
- Report `R` and `R_vec` as continuous estimates: median and IQR over the
  80 (seed, layer, column) cells per level, plus each seed's own median.
  Only the 2 seeds are independent, so no confidence interval is claimed.
  Also report the debiased arm's rank trajectory at ε = 1e4.
- Also report, per level, overall and per seed, the fraction of cells in
  each column class. Classes use the reading's cuts and precedence:
  `contracted` (`R_vec` < 0.5), `linear` (`R` ≥ 0.8), `partial` (0.5 ≤ `R`
  < 0.8), `unclassified`. This is descriptive and does not change the
  verdict. It is there so a split across columns is not hidden by the
  median (added 2026-12-09, before any probe data, at QA's suggestion).
- **Reading (exploratory, fixed now).** The verdict is advice on a
  noise-memory factor for N2, applied in this order (first match wins):
  1. *Contraction:* median `R_vec` < 0.5 at both noise levels. This is
     conservative, because divergence between trajectories only raises
     `R_vec`. The 0.5 cut corresponds to a per-round contraction factor ρ
     below about 0.97 at T = 32 [auditor's derivation]. Propose a
     noise-memory factor for N2, as a separate, tested `src/` change.
  2. *Linear adequate:* median `R` ≥ 0.8 at ε = 1e3. No change to N2.
  3. *Partial contraction:* median `R` in [0.5, 0.8) at ε = 1e3. The
     summed-variance model overstates retained noise by up to 2×, which is
     the bias that made `n2_rw` over-conservative in the N1 synthetic
     check. Calibrate a factor.
  4. *Inconclusive* otherwise. Keep the linear rule and report it.
- **Transfer.** Contraction depends on lr, local epochs and how often the
  clip binds. The probe runs at N = 10 with 1,024 records per client, while
  v3 has about 45 records per client at N = 1000. The verdict must be
  re-checked in v3's clip-only pilot (gate (c)) before it is used there.
- **Transfer, quantified [derived, first order; added 2026-12-09].**
  - `training.py` builds a fresh SGD optimizer (momentum β = 0.9) for every
    local loop. To first order, local training pulls a noise component
    back by about `η·λ·c_E` per round, where λ is the local curvature
    along that direction and `c_E = Σ_{k=1..E} (1 − β^k)/(1 − β)` over the
    round's E optimizer steps. The derivation is the Novelty session's,
    relayed and checked by QA; the step counts below are this session's,
    read from the specs.
  - Probe: 1,024 records, batch 32, 3 local epochs, so E = 96 and
    c ≈ 870. The cap applies after the 10% validation split
    (`partition_record_counts`). A W3 rerun1c run in the same regime
    (`ffalora-lr8-as106_s2040`) records 1,024 examples per client in
    every round, so E = 96 [measured from its `train_rounds.csv`].
  - The analysis script computes E and c_E for every probe run from that
    run's own `train_rounds.csv` (`examples / active_clients`),
    `batch_size`, `local_epochs` and `local_momentum`, and reports them in
    `local_steps`. The probe-to-v3 ratio is to be quoted from those values
    and from v3's fixed regime once gate (f) sets it, not from the
    estimates here.
  - v3 at about 45 records: 2 batches per epoch, so E = 2·epochs. At 1
    epoch c ≈ 2.9 (about 300× weaker than the probe); at 3 epochs
    c ≈ 17.8 (about 49× weaker). v3's epoch count is fixed by gate (f).
  - λ may also differ between the regimes, and at the probe's step count
    `η·λ·c_E` can exceed 1, where the first-order form no longer holds. So
    these ratios are orders of magnitude, not predictions.
  - Consequence: even if the probe finds contraction, v3 may sit near the
    random-walk regime, where the coded summed-variance model is roughly
    right. The probe's verdict must not be carried to v3 without one of
    the two checks below.
- **Matched-step arms (approved by the user on 2026-12-09, all 12 runs; queued after the two probe sweeps).**
  `configs/sweeps/c1_noise_probe_steps.toml`: FFA r = 8 at
  `max-records-per-client` = 45, at 3 local epochs (E = 6, c ≈ 17.8) and
  at 1 local epoch (E = 2, c ≈ 2.9). Everything else is as in the probe:
  N = 10, SMPC ε ∈ {1e4, 1e3, 1e9}, seeds 2070–2071. That is 12 runs; the
  1-epoch pair was added on 2026-12-09 at the suggestion of the QA and
  Novelty sessions.
  - Each epoch count is read on its own with the same script and reading
    (`--local-epochs 3` / `--local-epochs 1`, each with its own `--out`).
    The script refuses to pool runs from different local regimes.
  - Check before reading: the script's `local_steps` must show E = 6 and
    E = 2 for these runs. Otherwise the record count after the split is
    not what this section assumes, and the arms are reported as such.
  - **Verdict carried to v3:** the verdict of the arm whose E matches the
    epoch count gate (f) fixes for v3; still re-checked by gate (c). If v3
    uses another epoch count, the nearer arm's verdict is a direction only.
  - **Trend read (fixed now, exploratory).** `--trend` over the three
    reports (E = 96, 6, 2), ordered by c_E from largest to smallest.
    - Primary: each seed's median `R_vec` at ε = 1e4. A seed is
      *monotone* if this never falls as c_E falls. The label is
      `consistent_with_monotone` if both seeds are monotone,
      `inconsistent` if neither is, else `mixed`.
    - Secondary, reported only: each seed's median `R` at ε = 1e3. The
      signal per round also changes with the epoch count, which is why
      `R_vec` at 1e4 is primary.
    - 2 seeds: a direction, with no significance claim. With no effect,
      a 3-point series is non-decreasing by chance with probability 1/6
      per seed, about 1/36 for both (1/2 per seed with 2 points); the
      output states this as `chance_monotone`. There is no tie tolerance,
      so near-equal values decide the label by noise; the per-point
      series is always reported with the label.
    - The E = 96 vs E = 6 contrast also changes the shard size (1,024 vs
      45 records), and curvature can differ with it. Only the E = 6 vs
      E = 2 pair varies the step count at a fixed shard size. So a
      monotone trend across all three supports, but does not isolate,
      c_E as the driver.
  - If these arms are not run, gate (c) alone must answer the question.
  - Order: after W3, `c1_noise_probe_v1` and
    `c1_noise_probe_ext_v1`, with the same runtime settings. No `src/`
    change.
- **Caveat.** `R` mixes the noise with signal changes between two
  trajectories, in either sign, which is why ε = 1e3 is included. With 2
  seeds this is a direction only.
- **Order.** Both probe sweeps run after W3: first `c1_noise_probe_v1`,
  then `c1_noise_probe_ext_v1`. They use the W3 runtime settings
  (`--num-cpus 4`, `OMP_NUM_THREADS=1`) and run sequentially.

**Result (2026-12-09; EXPLORATORY, 2 seeds; not yet audited).**
*Its `R` values are superseded by the "Correction (2026-12-09, integrity
audit)" note after the matched-step result. They read the
validation-selected checkpoint, not round 32. Kept as recorded.*
Sweeps `20261209T_c1_noise_probe_v1` and `20261209T_c1_noise_probe_ext_v1`,
all 8 runs completed, one code fingerprint (`7bea4dca…`). Output:
`results/sweeps/20261209T_c1_noise_probe_v1/c1_noise_probe.json` (script
SHA-256 `b03f440a…`).
- **Reading: `linear_adequate`** (rule 2): median `R` at ε = 1e3 is 0.86
  (≥ 0.8). Rule 1 does not apply: median `R_vec` is 0.93 at 1e4 and 0.88
  at 1e3.

| ε | median `R` (IQR) | median `R_vec` (IQR) | seed medians `R` / `R_vec` | columns linear / partial / contracted |
| --- | --- | --- | --- | --- |
| 1e4 | 0.87 (0.83–0.97) | 0.93 (0.90–1.01) | 2070: 0.96 / 0.98; 2071: 0.85 / 0.90 | 0.83 / 0.17 / 0 |
| 1e3 | 0.86 (0.78–0.91) | 0.88 (0.81–0.93) | 2070: 0.77 / 0.81; 2071: 0.91 / 0.93 | 0.66 / 0.34 / 0 |

- No column of 80 is in the contracted class at either level. The
  partial columns are seed-dependent: 0% and 35% at 1e4 and 60% and 7.5%
  at 1e3, for seeds 2070 and 2071. Per-seed medians at 1e3 straddle the
  0.8 cut (0.77 and 0.91).
- Local regime check: every FFA run records 1,024 examples per client,
  E = 96 steps, c_E ≈ 870 [measured from its own records].
- Interpretation [inferred]: the net excess energy in `B` after 32 rounds
  is about 0.86–0.93 of the summed variance (overall medians; per-seed
  medians 0.77–0.98). `b_ε − b_clip` also contains noise-induced
  divergence of the trajectory, which adds energy (consistent with the
  1e4 `R_vec` q3 of 1.01), so this is the net quantity, not pure retained
  noise; the controller needs the net quantity. This holds despite the largest
  first-order pull-back factor in the planned series. To first order this
  implies little curvature along the noise directions (`η·λ·c_E` small).
  The coded summed-variance model therefore overstates retained noise by
  roughly 7–16% here (1/0.93 to 1/0.86), which the pre-registered reading treats as adequate:
  **no noise-memory change to `src/`**.
- Debiased arm at ε = 1e4 (descriptive): total trainable rank over the 5
  layers goes 10 → 16 or 20 at round 4 → 5 (`rank_min` = 1 per layer)
  from about round 26 on, on both seeds. **Allocated** rank stays at 20 and
  24 to round 32: the drop is freezing (`rank.py` `_freeze_score`), not
  pruning. Selected validation accuracy 72.2 / 73.2, against 74.2 / 74.9
  for FFA r = 8 at the same ε and 74.4 / 74.9 clip-only (seeds 2070 /
  2071). Two seeds and no test.
  - The freezing is not driven by the noise model [inferred from code].
    In `_freeze_score` a smaller `noise_total` raises the debiased signal,
    hence the allowance, hence freezes more. Correcting the 7–16%
    overstatement would not recover the gap. QA's approximate offline
    replay [computed, QA] finds most frozen columns still at 1.1–13× their
    summed-variance noise term at round 32, and rescaling the noise by
    0.93 or 0.87 changes the count of positive-energy columns by at most 1.
  - Parallel: W3's no-DP `energy` Dynamic FFA-LoRA also sits 1.2 pp below
    FFA r = 8 (75.10 vs 76.29 mean selected validation). Freezing costs
    accuracy with or without noise accounting [inferred]. That, not the
    noise model, is the point carried into v3.
- At ε = 1e3, FFA r = 8 reaches 69.7 / 69.1.
- Transfer: this is N = 10 with 96 local steps. The matched-step arms
  (E = 6, E = 2) were queued before this result and started at 09:22 UTC.
  Because the probe is already near the random-walk value, the trend read
  has a narrow range to move in (seed medians of `R_vec` at 1e4: 0.90 and
  0.98; the arms can rise at most to about 1, a range comparable to one
  IQR of 0.12–0.14). The label will likely be decided by noise; it is
  reported with the per-point values, and `consistent_with_monotone` or
  `mixed` carries little weight.
- Consequence for v3 [inferred; **regime-conditional, see the matched-step
  result below**]: at 1,024 records the summed-variance (random-walk) model
  is adequate and conservative by at most about 16%. v3's open question is
  whether the cut and freeze rules beat RMT/ScreeNOT, fixed r and
  client-level FedSVD at the same tuning budget.

**Matched-step result (2026-12-09; EXPLORATORY, 2 seeds; not yet
audited).** *Its `R` readings, trend and carry-over conclusions are
superseded by the correction note below. The accuracy figures stand.
Kept as recorded.* Sweep `20261209T_c1_noise_probe_steps_v1`, 12/12 runs
completed, same code fingerprint (`7bea4dca…`). Reports
`c1_noise_probe_e3.json`, `c1_noise_probe_e1.json` and
`c1_noise_probe_trend.json` in that sweep directory (script `b03f440a…`).
The `local_steps` check passed: 45 records per client, E = 6 and E = 2,
c_E ≈ 17.8 and 2.9 [measured from each run's records].

| arm | E (c_E) | reading | ε = 1e4 median `R` / `R_vec` | ε = 1e3 median `R` / `R_vec` | columns partial at 1e4 / 1e3 |
| --- | --- | --- | --- | --- | --- |
| probe, 1,024 records | 96 (870) | `linear_adequate` | 0.87 / 0.93 | 0.86 / 0.88 | 0.17 / 0.34 |
| 45 records, 3 epochs | 6 (17.8) | `partial_contraction_calibrate_factor` | 0.60 / 0.60 | 0.72 / 0.72 | 1.00 / 0.96 |
| 45 records, 1 epoch | 2 (2.9) | `partial_contraction_calibrate_factor` | 0.76 / 0.76 | 0.75 / 0.75 | 0.53 / 0.88 |

No column is in the contracted class in any arm.

- **Trend read (pre-registered): `inconsistent`.** Neither seed is
  monotone. Seed medians of `R_vec` at ε = 1e4 by E = 96 / 6 / 2: seed
  2070 0.98 / 0.62 / 0.88; seed 2071 0.90 / 0.58 / 0.64. Chance rate of
  "consistent" under no effect: 1/6 per seed, 1/36 for both.
- **Direction against the first-order model.** The first-order story
  predicts *less* contraction with fewer steps (smaller c_E). Instead the
  45-record arms, with 49–300× smaller c_E, contract *more* than the
  1,024-record probe. So c_E does not order the results across shard
  sizes [measured, 2 seeds].
- Within the fixed 45-record shard, E = 6 is below E = 2 at ε = 1e4 on
  both seeds (0.62 vs 0.88; 0.58 vs 0.64), but about equal at ε = 1e3
  (0.69 vs 0.75; 0.75 vs 0.75). The difference is about one seed-IQR and
  did not replicate across ε levels: a descriptive difference, not a
  within-shard c_E effect.
- Interpretation [inferred, untested]: the data regime, not the local step
  count, dominates. With 45 records the clean signal is weaker (clip-only
  selected validation about 64% against 74.4–74.9% at 1,024 records), and
  the local loss may be more curved along the noise directions. This
  section cannot separate these.
- Accuracy (selected validation, seeds 2070 / 2071): clip-only 63.7 / 64.2
  (3 epochs) and 63.8 / 64.2 (1 epoch); ε = 1e4 61.6 / 61.7 and 59.8 /
  60.2; ε = 1e3 54.9 / 52.3 and 46.6 / 45.1.
- Noise cost at ε = 1e4 (clip-only minus ε = 1e4, mean of 2 seeds;
  selected validation / final validation / test): 3 epochs 2.31 / 3.12 /
  1.71 pp; 1 epoch 4.03 / 5.16 / 3.71 pp; so 1.7–5.2 pp at 45 records,
  against 0.11 / 0.42 / 0.73 pp at 1,024 records.
- Descriptive, 2 seeds: the 1-epoch arm has both less contraction (`R_vec`
  0.76 vs 0.60 at 1e4) and the larger noise cost. That is internally
  consistent (more net noise kept, more accuracy lost) but is not evidence
  of a mechanism.
- **Nonlinear-regime caveat (QA).** At 45 records the noise at ε = 1e4
  costs 1.7–5.2 pp, so it is no longer a small perturbation. `b_ε − b_clip` is
  then partly a different trajectory, and "partial contraction" may be
  divergence that happens to carry less energy rather than pull-back. The
  linear-response reading of `R` is weaker here than in the probe.
- **What carries to v3: unresolved (deviation from the carry rule above,
  recorded 2026-12-09).** The rule fixed before the run said the
  matched-step verdict is carried to v3. That rule assumed the local step
  count drives retention, which the `inconsistent` trend contradicts. The
  matched arms copy v3's per-client local steps, but their global model
  trains on 450 records in all (clip-only about 64%). v3 at N ≈ 1000
  trains on about 45k records per round, closer to the probe's 10k and its
  ~75% regime. If the global data regime drives retention, the probe is
  the better proxy; if local steps do, the matched arms are. The data
  cannot say which. So, at N = 10, the summed-variance model overstates
  the net excess energy by about **1.0–1.15× (probe regime) to 1.3–1.7×
  (matched-shard regime)** [derived from the medians]. Neither is carried
  to v3 as a default; gate (c) measures it at v3's own N. **No `src/`
  change has been made**; any noise-memory factor is a separate, tested
  change that needs the user's agreement.
- Note on direction (QA, from `rank.py`): if the noise is overstated,
  the energy cut under-grows the allocated rank, while the freeze test
  freezes *less* (smaller debiased signal, smaller allowance). A correction
  of `R` would therefore move allocated and trainable rank differently,
  and would not by itself recover the debiased arm's accuracy gap.

**Correction (2026-12-09, integrity audit): the `R` readings above used the
wrong checkpoint.** The reports and text above are kept as recorded. This
note supersedes their `R`-based readings.
- **Cause [verified in code].** The script read `B` from
  `checkpoints/final_model.pt`. At the last round, `server_app.py` loads
  `best_validation_checkpoint.pt` and saves *that* model as
  `final_model.pt`. So `b_ε` and `b_clip` came from each run's
  validation-selected round (15–32), not round 32.
- They were divided by noise summed over all 32 rounds, and `b_ε` and
  `b_clip` could come from different rounds. The integrity auditor found
  this by comparing checkpoint bytes.
- **Fix.** `scripts/c1_noise_probe_analysis.py` now reads the round-T
  global `B` from `fedavg_server_checkpoint.pt` by default
  (`--b-source round_t`), and checks that its `round` is 32.
  - `--b-source final_model` reproduces the original reports. This was
    checked: the probe and E = 6 level tables match exactly.
  - The round-T mapping was checked on the three FFA runs whose selected
    round was 32: there, both reads give identical `B`.
- **Corrected reports** (script SHA-256 `92f039ce…`; same runs; nothing
  rerun):
  - `20261209T_c1_noise_probe_v1/c1_noise_probe_roundT.json`;
  - in `20261209T_c1_noise_probe_steps_v1/`: `c1_noise_probe_e3_roundT.json`,
    `c1_noise_probe_e1_roundT.json` and `c1_noise_probe_trend_roundT.json`.

| arm | reading | ε = 1e4 median `R` / `R_vec` | ε = 1e3 median `R` / `R_vec` | columns linear at 1e4 / 1e3 |
| --- | --- | --- | --- | --- |
| probe, 1,024 records, E = 96 | `linear_adequate` | 0.95 / 0.97 | 0.96 / 0.97 | 0.95 / 0.99 |
| 45 records, E = 6 | `linear_adequate` | 1.00 / 0.99 | 0.99 / 0.99 | 1.00 / 1.00 |
| 45 records, E = 2 | `linear_adequate` | 1.00 / 0.99 | 0.99 / 0.99 | 1.00 / 1.00 |

- Every per-seed median is between 0.95 and 1.01. No column contracted.
  The trend label is `mixed`, which carries no information when every
  point is about 1.
- **What this withdraws:**
  - "partial contraction" at 45 records;
  - the 1.3–1.7× and 1.0–1.15× overstatement factors;
  - the 7–16% overstatement in the probe regime;
  - "c_E does not order the results" and the data-regime interpretation
    of `R`;
  - the "what carries to v3: unresolved" deviation.
- **Corrected reading [measured, N = 10, 2 seeds, noise levels that are not
  privacy].** In all three regimes, the summed-variance (random-walk) model
  matches the net excess energy in `B` after 32 rounds to within about 5%.
  - The coded `debiased` noise model needs no factor in any regime
    measured.
  - **No noise-memory change to `src/`.**
  - v3 gate (c) still re-measures `R` at v3's own N, now with the corrected
    read.
- **What stands.** These are accuracy-based and read from
  `final_metrics.json` and `history.csv`:
  - the noise costs (0.11–0.73 pp at 1,024 records; 1.7–5.2 pp at 45);
  - the debiased arm's accuracy gap, and its attribution to the freeze
    test.

  QA's offline replay of the freeze decisions used the R scale, so its
  "0.93 or 0.87" rescaling is moot. Its conclusion, that the noise model
  does not explain the gap, is unchanged.
- **Status.** This correction was accepted by the integrity audit
  (2026-12-09). Downstream notes that
  cite the withdrawn factors must be updated, including the Novelty ledger
  §3g items 1, 2 and 9 (another worktree; the Novelty session reports
  them corrected, 2026-12-09). Gate (i) needs no change: its figures are
  accuracy-based.

### C1 v3 — N ≈ 1000 (DRAFT, 2026-12-09; audited once (BLOCK, fixed); not approved, not launched)

**Framing.**
- **N2** is the method: a noise-aware column-selection controller. The
  *coded* `debiased` policy is one instance of it, with a summed-variance
  (random-walk) noise model: `rank.py` accumulates `noise_total` and
  subtracts it in `signal_energy`. C1 outcomes of the coded policy are
  reported as "debiased (summed-variance)", not as N2. N2's noise model is
  fixed only after the noise probe.
- **N1** is its theory: *component selection*, meaning keep a `B` column
  only if its clean (clipped) signal energy exceeds its noise cost, written
  in terms of this repo's `aggregate_noise_variance()`, not idealized
  central DP. With a random frozen `A`, choosing the "first r" columns is a
  corner case of selection, not the general rule.
- N1 *offers an explanation, to be tested*, of the conflicting published
  results on adapter rank under DP. It does not claim to reconcile them.

**Testbed.**
- CIFAR-10, 64 px, IID, N ∈ {300, 1000}, ε ∈ {4, 8}, δ = 1e-5.
- T = 32 rounds, fixed. Per-round noise is calibrated to T, so running past
  T would exceed ε. Stopping early leaves the calibrated ε as a valid but
  looser bound, at a cost in accuracy. Choosing a round by validation
  accuracy is post-processing and does not change ε.
- `fraction_fit` = 1, because `calibrate()` does not model sampling
  amplification.
- Cmax = Smax = 1, `client-update-clip` = 1, sensitivity 2.
- SMPC-DP and LightDP arms only. Local (vanilla) noise is infeasible here:
  about 40 noise norm per round even at N = 1000, ε = 8.
- Records per client after the 10% holdout: about 150 at N = 300 and 45 at
  N = 1000, which is 2 minibatches per epoch.

**Accountant table [derived, `calibrate(ε, 1e-5, 32, 2, N, 1, 1)`].**
- `m` is the number of clients aggregated in a round.
- The noise norm is `√(σ²·D)` over the FFA r = 8 upload, D = 25,610 values;
  it is not a per-column quantity.
- The per-column threshold is `C_out·32·σ²·(1 + 2√(2/512))`, the debiased
  rule's 32-round bar.

| N | ε | method | m | σ² per coord | noise norm / round | per-column threshold |
| --- | --- | --- | --- | --- | --- | --- |
| 300 | 4 | SMPC | 300 / 299 | 2.41e-3 | 7.85 | 44.3 / 44.5 |
| 300 | 4 | LightDP | 300 / 299 | 4.09e-3 / 9.88e-3 | 10.2 / 15.9 | 75 / 182 |
| 300 | 8 | SMPC | 300 / 299 | 6.82e-4 | 4.18 | 12.6 |
| 300 | 8 | LightDP | 300 / 299 | 1.16e-3 / 2.80e-3 | 5.45 / 8.47 | 21 / 52 |
| 1000 | 4 | SMPC | 1000 / 999 | 2.15e-4 | 2.35 | 3.97 |
| 1000 | 4 | LightDP | 1000 / 999 | 3.67e-4 / 8.87e-4 | 3.07 / 4.77 | 6.8 / 16.3 |
| 1000 | 8 | SMPC | 1000 / 999 | 6.11e-5 | 1.25 | 1.13 |
| 1000 | 8 | LightDP | 1000 / 999 | 1.04e-4 / 2.52e-4 | 1.63 / 2.54 | 1.9 / 4.6 |

LightDP's noise is about 2.4× higher when one client straggles
(m = N − 1). v3 must decide whether stragglers are simulated and use the
matching column (see gate (h)).

For comparison, v1's **unclipped** no-DP final column energies were 5–30, at
16 rounds and from one seed (2029). They were read from the
validation-selected round, not necessarily round 16 (see the correction
note). The clipped energies at N = 1000 are
unknown, which is why gate (c) exists.

**Arms.**
- `head_only` (anchor);
- FFA-LoRA fixed r: r_max = 8, plus the best fixed r from a screen of
  r ∈ {1, 2, 4, 8};
- Dynamic FFA-LoRA with `energy`;
- Dynamic FFA-LoRA with `debiased` (as coded: summed-variance noise
  model). **The N2 method arm is on hold**
  until the noise probe answers linear vs stationary accumulation (see the
  N1 note below). *(Answered 2026-12-09 by the corrected probe: linear,
  R ≈ 0.95–1.00 in every regime measured; see the correction note. The
  hold now rests on the basis question and on gates (c) and (i).)*
- **DyLoRA-style random rank**, a **ScreeNOT / random-matrix hard
  threshold** on the aggregated `B`, and a **per-round random-matrix
  denoiser** on the aggregated `B`. None is implemented yet. Each needs a
  `src/` change, made after W3 and with tests.
  - The random-matrix baselines are the key ones: if they match N2, N2's
    novelty reduces to the noise accounting.
  - DP-DyLoRA's rank rule (uniformly random each round, not tied to noise)
    is what the random-rank baseline reproduces.
  - A denoiser saves no uplink bytes, so accuracy and bytes are reported as
    separate axes.
- **Server re-factorization baselines, FedSVD-style and FedASK-style.**
  - FedSVD (arXiv 2505.12805) re-factorizes `BA` by SVD. FedASK (arXiv
    2507.09990) uses a sketch, QR and SVD. Both broadcast a new `A` every
    round.
  - Both papers use record-level DP-SGD, and FedSVD does so although it
    says "client level". So their published numbers go to related work
    only.
  - As baselines, re-implement only the server-side re-factorization, as
    post-processing of our client-level SMPC/LightDP aggregate.
  - Tune their key knob (e.g. FedSVD's refactor interval, 1–10 rounds)
    with the same tuning budget and seeds as our methods.
  - Byte accounting includes the downlink `A`, so these arms give up
    FFA-LoRA's "`A` never communicated" property.

**N1 synthetic check (exploratory, Novelty session; numpy least squares,
16 columns, 5 seeds;
`infallible-panini-ba89b8/results/synthetic/n1_20261209T034011Z/per_cell.csv`).**
Values below were re-read from that file on 2026-12-09. Lower is better.
- Most cells are corners, where the oracle keeps 0 or all 16 columns.
  Pass-rate scorecards are dominated by them, so do not cite one.
- Informative cell, `ideal`, N = 100, z = 1, T = 20 / 80:
  - debiased-style selection (`n2_stat`): 1.92 / 1.89;
  - oracle subset: 1.96 / 1.88;
  - keep-all (`r16`): 2.40 / 2.29;
  - random-walk variant (`n2_rw`): 4.92;
  - per-round random-matrix denoiser (`rmt_round`): 0.76 / 0.72.
- N = 1000, z = 4 (`ideal`), the regime v3 targets:
  - `n2_stat`: 0.37 / 0.35;
  - keep-all: 0.38 / 0.36;
  - oracle: 0.38 / 0.36;
  - `n2_rw`: 2.25 / 4.45;
  - `rmt_round`: 0.14.
- Failures at N = 10:
  - `n2_stat`: 882 at z = 1, T = 20, where the clip binds in 95–98% of
    rounds (`ideal` and `hetero` variants: `clip_fraction_r16` = 0.95 and
    0.98, since `ideal` uses C = 3); the oracle is 4.92. In the `clip`
    variant it gives 15.2 / 18.7 against an oracle of 3.7 / 3.9.
  - `rmt_round`: 2738 (`ideal`, z = 4, T = 80).
- **Which variant is coded.** The current `RankController` sums per-round
  noise variance (`noise_total`), so it corresponds to `n2_rw`, not to
  `n2_stat`. In the synthetic N = 1000, z = 4 cell, `n2_rw` keeps only
  3.8 / 0.2 of 16 columns. `n2_stat` keeps about 15.5 and matches the
  oracle. But `n2_stat` blows up at N = 10, where the clip binds in at
  least 95% of rounds.
- Reading:
  - The noise model decides whether the coded policy is too conservative
    in v3's regime. The C1 noise probe measures exactly this on the real
    pipeline.
  - A per-round denoiser beats every column subset on error, and
    selection saves no bytes where keep-all is optimal. So the method arm
    is held for two reasons, the basis and the noise model; not because
    selection fails.
  - The synthetic model plants the theory's spectrum by construction, so
    this is a sanity check, not evidence.

**N1 v2 synthetic check (exploratory; Novelty session, its ledger §3f, run
`n1v2_20261209T043006Z` in its worktree; relayed by QA on 2026-12-09; not
re-read by this session).** Background only; nothing here is specified.
- In the SVD basis an interior best `k` is common: 108 of 160 cells. Cutting
  there gives 1.6–2.4× lower error than keeping r = 16. Part of this is
  built in, because the test plants rank 4.
- The zero-budget per-column upper-CI estimator (E3) has safe tails.
- Every noise-energy estimator cuts too deep where the directions are flat.
  This points to curvature weighting, a v3 hypothesis that is untested and
  needs a literature check first.
- Q4 (the controller lands near the best fixed `k`) failed by its rule.
- The bytes advantage is about 0.58× over the whole run, not the 0.16×
  quoted for post-decision rounds. Any bytes claim must use whole-run
  accounting.
- Novelty reports mixed regimes across columns as the norm; the noise
  probe reports the per-column class fractions for this reason.

**Real-data spectrum check (exploratory; QA session, relayed 2026-12-09; not
re-read by this session).**
- Source: final `B·A` singular spectra from the P1 FFA r = 8 no-DP runs,
  seed 2026, 8 cells × 5 layers.
- The top-1/2/4 energy shares are 0.27–0.88 / 0.46–0.93 / 0.71–0.96,
  against 0.125 / 0.25 / 0.5 for a flat spectrum. Real adapter updates are
  concentrated, so a cut in the SVD basis is plausible here.
- These are unclipped no-DP weights. The v3 clip-only pilot (gate (c))
  must re-measure the spectra with clipping on.
- QA reports (2026-12-09) that this check also read `final_model.pt`, the
  validation-selected round, not the last round. The concentration
  finding is descriptive and probably insensitive to the round, but it
  was not re-checked. Gate (c) reads round T.

- **Prior art.** This is the Novelty session's reading, relayed by QA on
  2026-12-09: roughly the first 40k characters of each paper verbatim, the
  rest summarized. Not re-verified here; re-check before citing.
  - DP-DyLoRA (arXiv 2405.06368): client-level DP-FedAvg with about 1M
    clients at ε 2 and 10; rank is uniformly random each round, not tied
    to noise.
  - FedASK (arXiv 2507.09990): record-level DP-SGD, fixed r = 64, `A`
    broadcast every round. Its venue is "NeurIPS 2025 under review", so do
    not cite it as a NeurIPS 2025 paper.
  - FedSVD (arXiv 2505.12805): record-level DP-SGD, 6 clients, ε 3 and 6,
    fixed r = 8, `A` broadcast every round.
  - None of the three ties the released rank to DP noise. FLoRIST (arXiv
    2506.09199), which is non-private server-side singular-value
    thresholding of the aggregated federated LoRA update, remains the
    closest prior art.
  - Andrew et al. (arXiv 1905.03871): the precedent for privatizing the
    clip count.
  - **Centralized-DP precedent for the principle.** Releasing fewer
    dimensions to improve DP signal-to-noise is established: gradient
    embedding perturbation (Yu et al., ICLR 2021) and projected DP-SGD
    (Zhou et al., "Bypassing the ambient dimension", ICLR 2021). Any
    novelty claim for N1/N2 or candidate (c) must therefore rest on:
    - the federated/adapter setting;
    - a data-driven threshold computed from the privatized aggregate;
    - clip-aware noise memory;
    not on the principle itself.
  - **Pre-emption: choosing k from a privatized matrix at its noise edge.**
    Koskela, Kulkarni and Raninen, "Federated DP Optimization via Low-Rank
    Preconditioning" (arXiv 2610.31069; id, version and date not verified
    here). Their §5 sets `k̂ = #{λ_i > σ(2√r + 2√log(2/ρ))}`.
    - It is record-level DP, applied to a preconditioner once at
      initialization.
    - It spends extra budget on a separate release and ignores clipping.
    - Their experiments fix k.
    - So thresholding a privatized matrix at its noise edge to choose k is
      not novel. Cite it as prior art.
  - Still unread and needed before claims:
    - arXiv 2601.21719, which argues LoRA's projection is not private in
      general; required before any C4 claim;
    - Upadhyay; Cai, Xia and Zhang; Singhal and Steinke: private PCA and
      subspace estimation.
- Related work only: FedASK, FedSVD (published numbers), AS-LoRA, LA-LoRA,
  SDFLoRA, FedPower. Verify every 26xx arXiv id before citing.

**Candidate (c), noted only; not specified until the noise probe returns.**
Each part is incremental. A contribution would be the combination, plus
evidence that the noise-memory estimate predicts. As restated by the QA
session:
1. Federated FFA-style adapters under client-level DP with SMPC/LightDP
   aggregation.
2. A per-round rank cut on the already-released noisy aggregate `B`. This
   is post-processing, so it costs no extra privacy budget.
3. Noise memory (stationary vs random walk) estimated online.
   - Preferred: a zero-budget estimator from the time series of released
     aggregates, i.e. how long injected noise persists across rounds.
   - Ablation: a privatized clip count (Andrew et al.-style), which spends
     budget. It needs the plaintext pre-clip-norm telemetry removed or
     privatized first.
4. Success means fewer uplink bytes at matched accuracy against:
   client-level re-implemented FedSVD, full-`B` random-matrix denoising,
   fixed r, and DP-DyLoRA random rank. Settings: N ∈ {300, 1000},
   ε ∈ {4, 8}.

Constraints on any future spec:
- **No "no `A` downlink" claim.** Clients can recompute `SVD(B·A)` from the
  broadcast global `B` and the seed, so baselines can skip the `A`
  broadcast too. Apply this to all methods equally and count bytes the same
  way.
- **The uplink saving needs a stated mechanism.** The server publishes
  `k_t` and the basis, and clients upload only their `k_t`-dimensional
  projection. The spec must show that sensitivity stays ≤ C after
  projection and clipping.

**Gates (all before pre-registration):**
- (a) The C1 noise probe result. A noise-memory change would mean a new
  code fingerprint before v3.
- (b) Accountant feasibility: the table above.
- (c) A **clip-only pilot** at each chosen N: FFA r = 8, SMPC ε = 1e9,
  32 rounds, 2 seeds; per-column final `B` energy measured.
  - An (N, ε) arm is informative if, on both seeds, at least 3 of 5 layers
    have a column above that arm's threshold. The threshold is the table
    value, scaled by the probe's median `R` if the probe rejects linear
    accumulation.
  - This pilot must be clipped and use near-zero noise, not no-DP, because
    no-DP skips clipping.
  - It must also re-measure noise accumulation at v3's own N, local
    epochs and records per client, not only the clipped signal. Add one
    noisy FFA r = 8 arm on the same seeds and read `R` and `R_vec` with
    the probe's script and reading. The noise-memory factor used by N2 in
    v3 comes from this measurement, not from the N = 10 probe
    (local-step transfer; see "C1 noise probe", "Transfer, quantified").
- (d) A **one-round cost pilot** at N = 1000 on CPU, labelled smoke test.
  It decides between the CPU and the lab 3090, and sets the budget.
- (e) **Accounting review.** Before any ε result, `calibrate` must be
  derived or reviewed independently for client-level sensitivity 2C
  (RESEARCH_STANDARDS: the client-update accounting is not validated).
- (f) **Regime at N.** Fix lr, local epochs and the clip C at about 45
  records per client by a rule written down in advance. Use validation
  accuracy only, on seeds separate from evaluation. Gate (c) logs how often
  clipping binds (`clients_over_clip`).
- (g) **Baselines implemented and tested.** The DyLoRA-style random rank
  and the ScreeNOT/RMT threshold must each be in `src/` with focused tests
  before pre-registration.
- (h) **Stragglers** decided (simulated or not), with the matching
  accountant column.
- (i) **Headroom per cell (proposed 2026-12-09 by Novelty, checked by QA;
  draft).** Add a clip-only FFA r = 8 arm to every v3 cell, and run the N2
  arm only in cells where fixed r = 8 at that ε is below clip-only by more
  than the seed noise, with the threshold fixed before any v3 run.
  - Basis [measured, probe; 2 seeds]: at ε = 1e4 (logged σ² per coordinate
    8.6e-5 / 9.5e-5) FFA r = 8 is below clip-only by 0.11 pp (selected
    validation), 0.42 pp (final validation) or 0.73 pp (test), all within
    one W3 run SD (0.64 pp). At ε = 1e3 (σ² ≈ 1e-3) the gap is 5.2 / 5.8 /
    5.4 pp.
  - By the accountant table, the N = 1000, ε = 8 SMPC cell (6.11e-5) sits at
    or below the probe's ε = 1e4 noise. Its headroom depends on the data
    regime: 0.11 / 0.42 / 0.73 pp in the 1,024-record probe regime, but
    1.7–5.2 pp in the 45-record matched-shard regime (selected validation,
    final validation and test; see the matched-step result) [measured at
    N = 10]. It is
    measured by the clip-only arm, not assumed. N = 1000, ε = 4 SMPC
    (2.15e-4), the LightDP cells and N = 300 fall between the probe's two
    levels.
    The "no ε below 4" statement is unchanged.
  - Caveats: equal σ² is not equal signal-to-noise; the per-client signal
    at 45–150 records is unknown until gate (c). And a controller's gain is
    only *approximately* bounded by the noise cost: fewer trainable
    coordinates also reduce the noise norm and redistribute the clip budget.
- The best-fixed-r screen: name its metric (validation accuracy), its ε
  (each arm's own) and its seeds, and add a confirm stage on fresh seeds.
  Otherwise the selected r is an unconfirmed selection.

**Hypothesis noted, not specified: Fisher-weighted freezing (Novelty,
2026-12-09; QA objections recorded).**
- Observation [measured, probe, 2 seeds]: the debiased arm at ε = 1e4 is
  below FFA r = 8 by 1.84 / 1.78 / 1.54 pp (selected validation / final
  validation / test), while the noise cost at that ε is within seed noise.
  No ratio to the noise cost is quoted: it ranges from about 2× to 17× by
  metric. W3's no-DP `energy` freeze cost (1.2 pp, 16 rounds, another
  policy) cannot be subtracted from it to give a DP-specific part.
- The loss comes from the freeze test (drift since the snapshot against
  its allowance), not from the energy cut (QA replay). A Fisher-weighted
  variant must therefore re-score the *freeze* decisions (drift weighted
  by diagonal Fisher), not only a per-column energy SNR.
- "No privacy budget" holds only for a post-hoc analysis. A deployable rule
  needs client-side Fisher on private data, which spends budget unless a
  public proxy is used.
- Prior art to check before any claim: Optimal Brain Damage saliency,
  AdaLoRA's sensitivity-based importance, and DP noise-allocation work.
- Not part of v3 until those checks are done and the user agrees.

**Outcomes.**
- Primary (C1's): uplink bytes to reach 90% of the same seed's no-DP
  FFA-LoRA r = 8 plateau. Also report the clip-only plateau.
- Secondary: the H1.2 direction rule and the byte-matched comparison,
  both as in v2.
- Seeds: at least 2 per cell. The final count comes from a power
  calculation using W3's `σ_run`.
- **Seed design (from W3, 2026-12-09).** W3 found the frozen-`A` draw
  detectable for FFA r = 8 without DP: `σ²_a` = 0.212, `σ²_d` = 0.116,
  `σ²_e` = 0.079 pp², F = 9.04 on (9, 18) df [measured; W3 write-up not yet
  audited]. Per W3's pre-registered reading, v3 varies `adapter-seed` and
  `seed` independently (crossed, or at least both varied), and every CI
  includes the `A`-draw component. A design that fixes one adapter seed
  would leave out about half of the run-to-run variance
  (`σ²_a`/total ≈ 0.52). These components come from N = 10 without DP;
  v3's own seeds must re-estimate them.

**Not claimed / not reported.**
- No ε ≥ 1e3 arm is a privacy result.
- No ε below 4 is promised. DP-DyLoRA needed about 1M clients for
  client-level DP at ε 2–10. That fits the accountant table above:
  N ≈ 1000 is near the floor for meaningful ε at this upload size.
- ε = 4 and 8 are reported as accountant outputs under this repo's
  calibration, not as validated privacy guarantees, until gate (e) is
  passed.
- LightDP is simulated (pairwise masks are simulated) and the SMPC baseline
  is idealized. Neither is production cryptography.
- **Telemetry is outside the DP claim.**
  - Under every DP method, clients also send plaintext metrics: their
    pre-clip norms (`update_norm`, `head_update_norm`,
    `adapter_update_norm`) and clip flags (`update_clipped`,
    `head_clipped`, `adapter_clipped`); see `training.py`.
  - The DP claim covers only the protected `B`/head upload, not this
    telemetry channel.
  - Verified 2026-12-09: these values are only logged (`train_rounds.csv`).
    The rank controller sees only the aggregated, noised `B` and the noise
    variance, which depends only on the public active-client count
    (`strategy.py`).
  - Rule: no in-run server decision (rank controller, adaptive clip, clip
    split) may use these values.
  - Any clip-aware noise estimate must privatize the clip count, as in
    Andrew et al.'s private clip-quantile estimation, and spend privacy
    budget on it.
- No "reconciles the rank conflict" claim.
- If CIFAR-100 is used later, the head grows to 51,300 values, so the
  noise grows too; recompute the table.

**Later, as separate protocols.**
- C2, selective rank recycling: parked until it is repositioned against
  FedSVD-style re-factorization.
- C4, a leakage audit of `B`-only updates, without the secret-`A` arm.
  Drafted 2026-12-09 at the user's request:
  [2026-12_c4_b_only_leakage_audit.md](2026-12_c4_b_only_leakage_audit.md).
- N1, the rank–noise crossover law. Drafted 2026-12-09 at the user's
  request:
  [2026-12_n1_rank_noise_crossover.md](2026-12_n1_rank_noise_crossover.md).
  If approved, its fixed-rank grid replaces the "best fixed r screen"
  above. Its predictor stage is a superset of gate (c).
