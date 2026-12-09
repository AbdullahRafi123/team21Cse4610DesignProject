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
  `final_model.pt`].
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
  analysis is done.
- For each noise level ε ∈ {1e4, 1e3}, seed, layer (5) and column (8),
  with `N_ε = C_out · Σ_r σ²_r`, where `σ²_r` comes from
  `privacy.aggregate_noise_variance` for the active-client count of each
  round:
  - `R = (‖b_ε‖² − ‖b_clip‖²) / N_ε`, the energy excess;
  - `R_vec = ‖b_ε − b_clip‖² / N_ε`. The same seed gives the same frozen `A`
    and data order, so the columns are paired.
- Report the median and quartiles of each over the 80 (seed, layer, column)
  cells per level, plus the debiased arm's rank trajectory at ε = 1e4.
- **Reading (exploratory, fixed now).**
  - *Contraction:* median `R_vec` < 0.5 at both noise levels. Divergence
    between trajectories only increases `R_vec`, so this reading is
    conservative. It leads to proposing a noise-memory factor for N2, as a
    separate, tested `src/` change before v3. The 0.5 cut corresponds to a
    per-round contraction factor ρ below about 0.97 at T = 32 [auditor's
    derivation].
  - *Linear adequate:* median `R` ≥ 0.5 at ε = 1e3. No change to N2.
  - *Otherwise:* inconclusive; report it and keep the linear rule.
- **Caveat.** `R` mixes the noise with signal changes between two
  trajectories, in either sign, which is why ε = 1e3 is included. With 2
  seeds this is a direction only.
- **Order.** Both probe sweeps run after W3: first `c1_noise_probe_v1`,
  then `c1_noise_probe_ext_v1`. They use the W3 runtime settings
  (`--num-cpus 4`, `OMP_NUM_THREADS=1`) and run sequentially.

### C1 v3 — N ≈ 1000 (DRAFT, 2026-12-09; audited once (BLOCK, fixed); not approved, not launched)

**Framing.**
- **N2** is the method: the existing debiased controller.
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
16 rounds and from one seed (2029). The clipped energies at N = 1000 are
unknown, which is why gate (c) exists.

**Arms.**
- `head_only` (anchor);
- FFA-LoRA fixed r: r_max = 8, plus the best fixed r from a screen of
  r ∈ {1, 2, 4, 8};
- Dynamic FFA-LoRA with `energy`;
- Dynamic FFA-LoRA with `debiased` (N2);
- **DyLoRA-style random rank**, and a **ScreeNOT / random-matrix hard
  threshold** on the aggregated `B`. Neither is implemented yet. Each needs
  a `src/` change, made after W3 and with tests. The threshold baseline is
  the key one: if it matches N2, N2's novelty reduces to the noise
  accounting.
- Related work only: FedASK, AS-LoRA, LA-LoRA, SDFLoRA, FedPower. Verify
  every 26xx arXiv id before citing.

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
- The best-fixed-r screen: name its metric (validation accuracy), its ε
  (each arm's own) and its seeds, and add a confirm stage on fresh seeds.
  Otherwise the selected r is an unconfirmed selection.

**Outcomes.**
- Primary (C1's): uplink bytes to reach 90% of the same seed's no-DP
  FFA-LoRA r = 8 plateau. Also report the clip-only plateau.
- Secondary: the H1.2 direction rule and the byte-matched comparison,
  both as in v2.
- Seeds: at least 2 per cell. The final count comes from a power
  calculation using W3's `σ_run`.

**Not claimed / not reported.**
- No ε ≥ 1e3 arm is a privacy result.
- ε = 4 and 8 are reported as accountant outputs under this repo's
  calibration, not as validated privacy guarantees, until gate (e) is
  passed.
- LightDP is simulated (pairwise masks are simulated) and the SMPC baseline
  is idealized. Neither is production cryptography.
- No "reconciles the rank conflict" claim.
- If CIFAR-100 is used later, the head grows to 51,300 values, so the
  noise grows too; recompute the table.

**Later, as separate protocols.**
- C2, selective rank recycling, after N2 works.
- C4, a leakage audit of `B`-only updates, without the secret-`A` arm.
