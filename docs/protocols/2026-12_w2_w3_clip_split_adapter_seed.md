# Protocol: W3 (`A`-seed variance) and W2 (head/adapter clip split)

*Status: pre-registered 2026-12-08, before any W2 or W3 run. Revisions 2–5
of the same day, also before any run, follow integrity-audit BLOCKs and a
peer critique (changes listed under Revision history). Both studies are
**exploratory at CPU scale**: 10 clients, CIFAR-10 at 64 px, 16 rounds,
frozen ResNet-18 with LoRA on `layer4`. Motivation is in
[the second-wave gap screen](../research/2026-12-08_second_wave_gaps.md)
(W2, W3). LightDP masks are simulated and SMPC-DP is an idealized baseline;
nothing here is production secure aggregation.*

## Shared setting

| Item | Value |
| --- | --- |
| Regime | 1,024 records per client, lr 0.05, 3 local epochs, batch 32, IID, 10 clients, 1 straggler simulated |
| Model | `ffa_lora` r = 8 and r = 2, `dynamic_ffa_lora` energy, `head_only` anchor (W3); `ffa_lora` r = 8 (W2) |
| Code | The W2/W3 change: `clip-groups`, `head-clip-fraction`, `adapter-seed`, `head-lr-multiplier`, per-group pre-clip norm diagnostics. Defaults reproduce earlier runs. |
| Selection metric | `selected_validation_accuracy` only; the test split never drives a decision. |
| Runner | `scripts/run_sweep.py`, simulation backend, CPU. About 1.5–3 min per run [measured: the 16 C1 `regime` cells and the P1 cell at this regime]: W3 (93 runs) about 3–5 h, W2 (up to 48 runs) about 1.5–2.5 h [estimate]. |
| Decisions | The sweep engine, then `scripts/w2w3_decisions.py` (`gate`, `w3`, `control`); no rule below is applied by hand. |

**C1 context.** The C1 sweep `20261208T_c1_dp_rank_v1` ended
`no_eligible_group`: no cell of its grid had FFA-LoRA ≥ 2 pp over head-only
(single seed 2029). Its largest gap, +1.26 pp, was in this regime. W3's
anchor re-measures that gain, and W2 is gated on it.

**Why this regime is fixed, not searched.** In the exploratory P1 runs
(seed 2026, seen data), this was the only cell where the final-round `B`
parameter norm (15.1) and head parameter norm (14.0) were comparable. These
are Frobenius norms of final weights from one seed: a **proxy** for, not a
measurement of, the per-round update norms that W2 clips. W3 measures the
update norms directly (below) before W2 runs. Using a regime picked from seen
data is a deviation from a clean design. It is acceptable here because P1
used a different seed and both studies compare arms *within* the regime. It
is still recorded as **Deviation 1**.

**What the seed controls.** The run `seed` fixes the client partition, the
validation split, head initialization, client shuffles, stragglers and DP
noise. Below, the "run-seed" factor means all of these together. Only the
frozen LoRA `A` draw moves to `adapter-seed`.

## W3 — `A`-seed variance decomposition (runs first)

**Mechanism.** `adapter-seed` seeds only the frozen LoRA `A` draw
(`-1`, the default, uses the run seed exactly as before). The test
`test_adapter_seed_changes_only_a` checks that a different `adapter-seed`
changes only `A`, and that `adapter-seed` equal to the run seed reproduces
the default draw bit-for-bit [code]. Against the code before this change,
the default reproduces the full model `state_dict` bit-for-bit (SHA-256 of
all tensors, r = 2 and r = 8, frozen and trainable `A`, seed 2040)
[verified 2026-12-08, one-off check; script and output in the Appendix].

**H3.** Over the run-to-run variance of `selected_validation_accuracy`, the
`A`-draw component is not negligible against the run-seed component.

**Sweep** `configs/sweeps/w3_adapter_seed.toml` (`w3_adapter_seed_v1`), no
DP, no selection:

- `measure`: 3 variants × 10 adapter seeds (101–110) × 3 run seeds
  (2040–2042) = 90 runs.
- `anchor`: `head_only` at the 3 run seeds = 3 runs. It answers whether `B`
  matters in this regime at all.

**Analysis (fixed now; `scripts/w2w3_decisions.py w3`).** For each variant,
fit a two-way crossed random-effects model with one observation per cell:

`y_ij = μ + a_i + d_j + e_ij`, with `i` the adapter seed (10 levels) and `j`
the run seed (3 levels).

- Mean squares `MS_A`, `MS_D`, `MS_E` with df 9, 2 and 18. Descriptive
  method-of-moments estimates: `σ²_a = (MS_A − MS_E)/3`,
  `σ²_d = (MS_D − MS_E)/10`, `σ²_e = MS_E`, truncated at 0. `σ²_e` absorbs
  the interaction and evaluation noise.
- `F = MS_A/MS_E` is distributed as `(1 + 3θ)·F(9, 18)`, with
  `θ = σ²_a/σ²_e`. All inference on the `A`-draw component uses this exact
  relation; there is no bootstrap.
- **Detectable:** `F > F_0.95(9, 18)` (≈ 2.46), i.e. p < 0.05.
- **Upper bound on `σ_a`** (conservative, ≥ 90% coverage by Bonferroni):
  - `θ_U = max(0, (F / F_0.05(9, 18) − 1)/3)`, with `F_0.05(9, 18)` ≈ 0.338;
  - `σ²_e,U = 18·MS_E / χ²_0.05(18)`, with `χ²_0.05(18)` ≈ 9.39;
  - `σ_a,U = √(θ_U · σ²_e,U)`.
- **Negligible:** `σ_a,U < 0.5 pp`, about half the evaluation-noise SE of a
  two-model difference (0.92 pp, C1 protocol). Neither detectable nor
  negligible is **inconclusive**.
- **Power note [derived].** With `F` ≈ 1, "negligible" needs `σ_e` below
  about 0.45 pp. At a typical `σ_e` near 0.8 pp, `σ_a,U` is about 0.9 pp, so
  "inconclusive" is the likely outcome when there is no `A` effect. The
  design can show a large `A` effect, but it can certify a small one only if
  the residual noise is small.
- **Primary variant:** FFA r = 8. It alone drives the outcome and the C1–C4
  guidance. The r = 2 and dynamic variants are secondary. For them,
  "detectable" uses Holm-adjusted p over all three variants; they are
  reported, but they do not change the outcome.
- `σ²_a` versus `σ²_d`: no ordering claim. `σ²_d` rests on 2 df. Both are
  reported as descriptive point estimates, with the exact 90% interval for
  `θ`.
- `anchor`: `B` gain = mean over run seeds of (FFA r = 8 score averaged over
  adapter seeds − head-only score at that run seed).

**Pre-registered interpretation (primary variant).**

- **`B` gain < 1.0 pp:** `B` contributes little in this regime, so a small
  `σ²_a` is expected trivially. W3 is reported as uninformative about
  regimes where `B` matters, whatever the components are.
- **Detectable:** multi-seed claims in C1–C4 must vary `adapter-seed` and
  `seed` independently.
- **Negligible (and `B` gain ≥ 1.0 pp):** pooling the two seeds, as all
  earlier runs did, is licensed **in this regime only**. That is still a
  reportable methodological check.
- **Inconclusive:** report `F`, p, `σ_a,U` and the components, and use
  crossed seeds in confirmatory runs.

Secondary (descriptive only):

- The same decomposition for test accuracy.
- For the dynamic variant: final mean trainable rank and cumulative uplink.
  The `A` draw decides which components exist to be frozen.
- Per-round pre-clip head and adapter norms, the adapter's squared-norm
  share, and the clients over the clip, for every adapter run.
- The run-seed factor also changes which images are in the validation
  split, so `σ²_d` includes evaluation-set variation. The write-up says so.
- The run-to-run SD of the FFA r = 8 score, used to restate W2's thresholds.

## W2 — head/adapter clip split (runs second, gated)

**Scope: an allocation under a noise model, not a DP claim.** In the C1
pilot P0 at ε = 8 (two rank policies, one seed, 256 records per client,
10 clients), neither run learned [measured]. At that ε the noise norm is far above
the clip [derived]. W2 therefore runs at ε ∈ {1e4, 1e3, 1e2}, which are
noise levels, not meaningful privacy. Its result is about how one clip
budget is split under isotropic Gaussian noise. A DP claim would likely need
many more simulated clients (N = 100–1000) or record-level DP [inferred],
and is out of scope here.

**Mechanism.** `clip-groups = head_adapter` clips the head coordinates to
`C·√f` and the adapter coordinates to `C·√(1−f)`. Here `C =
client-update-clip = 1` and `f = head-clip-fraction`. The noise is one
isotropic Gaussian mechanism, so `f` is the only free knob: it moves clip
budget between groups, not noise. Because the squared bounds sum to `C²`,
every clipped delta has norm ≤ `C`. Every mechanism in the code (vanilla,
smpc, lightdp) calibrates its data-independent noise only through the
sensitivity `2C`, so that sensitivity, the noise and the accountant are
unchanged for all three [derived + code]. The reported ε is still not a
validated guarantee (RESEARCH_STANDARDS). The tests
`test_group_bounds_preserve_the_joint_sensitivity` and
`test_head_adapter_clipping_respects_every_bound` check the bound.

**Prior art (added 2026-12-10).** This construction is not new. It is
the α-split of Luque, López & Sant, "Component-Aware Differential Privacy
for Federated Multilingual Speech-LLMs", arXiv 2609.11762 (SLT 2026),
applied there to encoder vs decoder LoRA rather than head vs adapter
[lit; abstract page read in full and the HTML to about 40k of 64k
characters by the QA and Novelty sessions, 2026-12-10; re-read before
citing]. W2 is dropped, so no claim rests on it.

**Gate (fixed now; `scripts/w2w3_decisions.py gate` on the finished W3
sweep).** The script requires the W3 manifest to be `finished` and all cells
to share one `code_sha256`. It writes `w2_gate.json` into the W3 sweep
directory; the launcher copies it into the W2 sweep directory, because the
engine itself does not enforce the gate. W2 runs only if all three hold in
W3's FFA r = 8 runs:

1. The mean `mean_preclip_adapter_sq_share` over runs and rounds is in
   [0.05, 0.95]. Otherwise one group carries almost no update mass, and a
   split can only take budget from the group that uses it.
2. The mean fraction of clients whose pre-clip norm exceeds `C = 1` is
   ≥ 0.5. Otherwise clipping rarely binds, and `f` changes little.
3. The `anchor` `B` gain is ≥ 1.0 pp.

The no-DP trajectory stands in for the DP one here. That is a proxy, and the
write-up says so. If the gate fails, W2 is not run. The failed check and its
values are reported as the W2 result: its premise does not hold at this
scale.

**H2.** At equal noise, some split `f` gives higher validation accuracy than
one joint clip, and neither tuning the joint clip `C` nor tuning the head's
learning rate under a joint clip closes the gap.

**Sweep** `configs/sweeps/w2_clip_split.toml` (`w2_clip_split_v1`):

1. **`split`**:
   - Seed 2050.
   - Arms: `joint` and `head_adapter`.
   - `f` ∈ {0.2, 0.5, 0.8}. 0.2 is about the head's share of the FFA r = 8 upload.
   - Noise levels: SMPC-DP with ε ∈ {1e4, 1e3, 1e2}.
   - Selection: the (`f`, noise) group with the largest `head_adapter − joint`
     gap, if ≥ 1.0 pp. The tie rule reduces to "larger gap", because no cost
     is declared.
2. **`confirm`**: seeds 2051–2053 at the selected (`f`, noise). Confirmed if
   the mean gap over the 3 seeds is ≥ 1.0 pp.
3. **Controls** (run only if `confirm` passes), at the selected
   (`f`, noise). Each control level is **chosen on the selection seed
   2050**, as the split was. It is then evaluated on the confirm seeds
   2051–2053, the same way the split was confirmed. All levels run on the
   confirm seeds; the decision uses only the level chosen on 2050.
   - **Learning-rate control** (`lr_select`, `lr_control`): joint clipping
     with the head's local learning rate at {0.25, 0.5, 2, 4} × lr
     (`head-lr-multiplier`; the adapter's rate fixed). When clipping binds,
     a split acts much like a per-group step size. A tuned joint `C`
     rescales both groups together, so it cannot separate the two; this
     control can.
   - **Clip-tuning control** (`c_select`, `joint_c_control`): joint
     clipping at `C` ∈ {0.5, 2.0}. Noise scales with `C`, as it would when a
     practitioner tunes `C`.
   - Level choice: the highest `selected_validation_accuracy` on seed 2050.
     Ties go to the level closest to the default (1.0 on a log scale), and
     remaining ties to the smaller level.

**Thresholds and error rates.** The only SE estimate available is
evaluation noise: about 0.92 pp for a two-model difference (C1 protocol).
Training-seed variance is not in it, so every SE below is a **lower bound**,
and every false-pass rate is **understated** until W3 measures seed variance.

- `split` bar, 1.0 pp, about 1.1 SE: a deliberately low screening bar.
  Against evaluation noise alone, about 1 − 0.86⁹ ≈ 74% of no-effect sweeps
  still select one of the 9 groups. `confirm` is the guard.
- `confirm` bar, 1.0 pp on a 3-seed mean with SE ≥ 0.53 pp, about 1.9 SE:
  a false-pass rate of about 3% against evaluation noise alone, and higher
  once seed variance is included.
- After W3, the write-up restates both rates with the measured run-to-run
  SD. The bars themselves do not change.

**Joint-arm duplicates.** The `joint` arm ignores `f`, so its three cells
per noise level are the same computation. The engine compares each
`head_adapter` cell with the joint copy at the same `f`, so the copies are
not pooled. Private aggregation averages in arrival order, so the copies may
differ in floating point [inferred]. Determinism check, fixed now: if
copies differ by more than 0.5 pp, the selection is reported as possibly
driven by aggregation-order noise. The copies cost 6 of the 18 `split` runs,
and one failed copy leaves `split` incomplete.

**Pre-registered interpretation.**

- **Gate fails:** W2 is not run; reported as above.
- **`split` ends `no_eligible_group`:** no split helps by ≥ 1 pp at this
  scale. This is the W2 falsifier and is reported as a negative result.
- **`confirm` ends `not_confirmed`:** the selection-seed gain did not
  replicate. Report it as not supported.
- **Control verdicts** (`scripts/w2w3_decisions.py control`). For each
  control, `d_s` = control score − `head_adapter` score on confirm seed `s`,
  paired by seed. The 90% CI of mean `d` is `mean ± t_0.95(2)·SD/√3`, with
  `t_0.95(2)` ≈ 2.92. Each one-sided bound holds at 95%.
  - **Reproduces the gain:** CI lower bound > −0.5 pp. The control is at
    most 0.5 pp worse than the split.
  - **Split better:** CI upper bound < 0.
  - Otherwise **inconclusive**.
- **Overall W2 verdict**, applied in this order:
  1. The learning-rate control reproduces the gain: the gain is reproduced
     by a per-group step size, so it is not reported as a clip-split effect.
  2. Otherwise, the clip-tuning control reproduces it: the gain is
     attributed to clip tuning.
  3. Both controls "split better": report an exploratory CPU-scale effect
     of the clip split under a noise model, at one noise level. Before it is
     a thesis claim, it needs a replication with many clients or at real ε.
  4. Otherwise **inconclusive**: the confirmed gain is not separated from
     the controls and cannot support H2. Report it with both CIs.
- **Precision note [derived].** With 3 paired seeds the CI half-width is
  about 1.69 × the SD of `d_s`. At an SD near 0.9 pp, that is about
  ±1.5 pp, so "inconclusive" is the likely verdict unless the effects are
  large. The verdict is reported with its CI either way.
- **A control stage incomplete** (`control` exits 2): no verdict. The
  confirmed gain is reported as uncontrolled and cannot support H2.
- For comparison only, the report also gives the same paired CI for the
  default joint arm (C = 1, m = 1) against `head_adapter` on the confirm
  seeds. The confirm decision itself stays the mean-gap rule above.
- Every decision JSON records the SHA-256 of `scripts/w2w3_decisions.py`,
  because the package `code_sha256` does not cover scripts.

**Secondary analysis (descriptive, not decisions):**

- Per-round `mean_preclip_head_norm`, `mean_preclip_adapter_norm` and
  `mean_preclip_adapter_sq_share` from `train_rounds.csv`.
- `clients_head_clipped` and `clients_adapter_clipped`.
- All noise levels side by side.

If the adapter's squared-norm share under joint clipping is already near
`1 − f` for the selected `f`, the split barely changes the allocation, and
the write-up says so.

## Order and gating

1. Wait for `20261208T_c1_dp_rank_v1` to finish. Changing `src/` earlier
   would trip its code-fingerprint check on resume. Analyse and audit C1
   before anything else.
2. Apply the W2/W3 change and run the test suite (verification before the
   requested runs).
3. The integrity auditor reviews this protocol and both specs
   (APPROVE/BLOCK).
4. Run W3, then `scripts/w2w3_decisions.py gate` and `w3` on it. If the
   gate passes, run W2, then `scripts/w2w3_decisions.py control` on it. All
   of this is chained and runs unattended; the engine and the decision
   script are the only decision-makers. *(The W2 part is superseded by the
   2026-12-09 change note below: W2 no longer runs automatically.)*
5. The results analyst writes up each sweep, and the integrity auditor
   reviews the write-up before it enters this file.

**Change (user decision, 2026-12-09, relayed by the QA session).** W2 no
longer starts automatically after W3, even if the gate passes. Reasons:
- with 3 evaluation seeds, the paired 90% CIs are about ±1.5 pp
  [estimate, QA], against the 0.5 pp margin;
- the next C1 direction (N ≈ 1000) may make W2 moot.

What happens instead:
- After W3, its run-seed variance feeds a power calculation: how many seeds
  W2 needs at the 0.5 pp margin.
- The user then gets a revised W2 or a recommendation to drop it.
- The post-W3 script still runs `w3` and `gate`, and it writes
  `w2_not_run.json` with this reason.

**W2 power calculation (2026-12-09, after W3; derived from measured W3
components; not yet audited).**
- Inputs: W3 `w3_decision.json` (sweep `20261209T_w3_adapter_seed_v1_rerun1c`),
  FFA r = 8, no DP. Truncated components: `σ²_a` = 0.212, `σ²_d` = 0.116,
  `σ²_e` = 0.079 (pp²), so the run-to-run SD is about 0.64 pp. The
  one-sided 95% upper bound on `σ²_e` is `18·MS_E/χ²_0.05(18)` = 0.151.
- Verdict modelled: the control's "reproduces the gain" test, i.e. the
  one-sided 95% lower bound of the mean paired difference above −0.5 pp.
  Power is computed at a true difference of 0 with the noncentral t.
- W3 cannot say how much of the seed effects cancel between two W2 arms
  at the same seed (W3 has one arm per cell). So three cases are given:

| SD of paired difference `d_s` | basis | power at n = 3 | 90% CI half-width at n = 3 | n for 80% / 90% power |
| --- | --- | --- | --- | --- |
| 0.40 pp | `√(2σ²_e)`: adapter and run-seed effects cancel | 0.43 | 0.67 pp | 6 / 8 |
| 0.55 pp | the same, with the `σ²_e` upper bound | 0.29 | 0.93 pp | 10 / 12 |
| 0.90 pp | `√(2·total)`: nothing cancels | 0.17 | 1.52 pp | 22 / 30 |

- These are lower bounds on the noise W2 would see: W3 has no DP noise,
  and W2 runs at SMPC ε ∈ {1e4, 1e3, 1e2}, which adds a fresh noise draw
  to every run.
- Cost [estimate]: W2 is 24 runs on seed 2050 (split, `c_select`,
  `lr_select`) plus 8 runs per confirm seed (confirm ×2, `C` control ×2,
  lr control ×4). That is 48 runs at n = 3, 72 at n = 6, 104 at n = 10 and
  200 at n = 22. Recent uncontended W3 cells took about 3.5–6 min each, so
  these are roughly 4, 6, 9 and 17 hours on this laptop. DP runs were not
  timed.
- Gate result (for the decision): pass. Adapter squared-norm share 0.62;
  `B` gain 2.0 pp on selected validation accuracy (1.81 pp on test:
  75.95 vs 74.14; the anchor has 3 runs). The fraction of clients over
  the clip is 1.0, but these are pre-clip norms from no-DP runs, where no
  clip is applied; under a clip of 1 the trajectory differs, so the
  binding fraction is counterfactual [inferred].
- QA recomputed the table from `cells.csv` and `w3_decision.json` and
  agrees, except that it gets n = 9 rather than 10 for 80% power in the
  0.55 pp row (a rounding-edge difference; 10 is kept as the conservative
  value).
- Middle option (QA): a 2-seed DP pilot of the confirm pair and controls
  at the noise level W2 would use, to measure the real SD of `d_s` before
  sizing W2 (about 8 runs per seed).

**Decision (user, 2026-12-09, given directly after the power calculation):
W2 is dropped.** Neither the revised W2 nor the 2-seed DP pilot runs.
- Basis: at n = 3 the verdict has 17–43% power at the 0.5 pp margin, and
  these figures are lower bounds because W3 had no DP noise. Adequate power
  needs 6–30 confirm seeds (about 6–17 h), and the C1 v3 direction
  (N ≈ 1000) may make the clip-split question moot.
- Consequence: the protocol makes no claim about the clip split or about
  the `c_select` / `lr_select` controls. The specs, the gate and
  `scripts/w2w3_decisions.py control` stay in the repository unchanged as
  the pre-registered design. The gate result above and `w2_gate.json` are
  descriptive records, not evidence for W2's hypothesis.
- `w2_not_run.json` in the rerun1c sweep directory still gives the reason
  in force when it was written ("no automatic W2; re-decide after a power
  calculation from W3"). It is a
  generated record and is not edited; this note supersedes that reason.
- Reopening W2 needs a new user decision and a new dated change note. The
  starting point would be the DP pilot above, to measure the SD of `d_s`
  with DP noise.

**Points for the W3 write-up (recorded 2026-12-09, before the write-up).**
- The FFA r = 2 secondary is not a variance result. 8 of 30 runs
  diverged (NaN validation loss from round 1) and sit at 10% or the
  round-0 value 14.1%; `MS_E` = 419. Its Holm "detectable" is reported as
  *not interpretable (bimodal, 8/30 diverged)*, not as a second detection.
- Likely cause [inferred, untested]: `lora-alpha` = 16 is fixed across
  ranks and the scaling is `s = α/r` (`adapters/lora.py`), so r = 2 has
  s = 8 against s = 2 at r = 8, with no clip under no-DP. The rank
  contrast is confounded with a 4× scaling. Dynamic FFA-LoRA is built at
  r_max = 8, so s = 2. If r = 2 matters later, rerun it at α = 4.
- Failures cluster by adapter seed (as103 3/3, as107 2/3, as109 2/3,
  as105 1/3), but a permutation of 8 random failures over 30 cells gives
  this much clustering with p ≈ 0.12 [QA, computed]. Do not call the
  divergence adapter-seed-determined.

## Deviations

1. The regime is fixed from seen P1 data, using a final-weight norm proxy.
   See *Why this regime is fixed* above. The C1 seed-2029 result for this
   cell (+1.26 pp) has also been seen. The anchor uses fresh seeds
   2040–2042, so there is no winner's-curse effect on the anchor itself.
2. Pre-clip per-group norms are reported to the server unprivatized. They
   are simulation diagnostics; a deployment would have to drop them or
   privatize them.
   - The DP claim covers the protected upload only, not this telemetry.
   - They feed no in-run server decision. Verified 2026-12-09: they are
     only logged to `train_rounds.csv`.
   - W2's gate uses them offline, and only from no-DP W3 runs.
   - No in-run use (adaptive clip, clip split, rank control) is allowed
     unless the value is privatized and charged to the budget.
3. W2's gate uses no-DP trajectories as a proxy for the DP ones.
4. **Execution: W3 v1 lost cells to out-of-memory; completed as rerun 1
   (2026-12-08/09, before any W3 or W2 result was analysed).**
   - *What happened (measured).* `20261208T_w3_adapter_seed_v1` ran
     90 attempts: 47 passed and 42 failed (the 90th was stopped). From the
     `as104` cells on, clients failed with numpy `_ArrayMemoryError`
     (allocating the 146 MiB CIFAR-10 training array). The engine's check
     rejected every run with a failed client update, so no failed run is
     used. The cause was the machine's commit limit: about 61 of 64 GB
     committed, with about 22 GB held by browsers and about 9 GB by the 20
     Ray client actors. The sweep was stopped during `as108`. The chain then
     wrote `w2_not_run.json` ("W3 incomplete") into the v1 sweep directory.
     That directory and all failed run directories are kept unchanged.
   - *Rerun.* `configs/sweeps/w3_adapter_seed_rerun1.toml` keeps v1's cells,
     base values, seeds and rounds. It changes only the sweep id and
     `reuse = "code"`. The 47 completed v1 runs are reused (same package
     code fingerprint), and the remaining cells run under new tags
     (sweep run id `20261209T_w3_adapter_seed_v1_rerun1`). Overwriting
     v1's failed tags is avoided this way.
   - *Runtime change.* The rerun and W2 use `--num-cpus 2` with
     `OMP_NUM_THREADS=1`: 10 Ray actors instead of 20, each still using one
     thread as in v1. The client computation is unchanged. Two things do
     differ: which actor runs a client, and the server process's thread
     count, which only affects validation arithmetic.
   - *Reproducibility caveat.* The pipeline is not bit-reproducible in
     either setting: FedAvg sums client updates in arrival order
     (`strategy.py`), so float rounding varies with timing.
   - *Check.* One completed v1 cell, FFA r8 `as101`/`s2040`, was rerun with
     the new runtime into a scratch directory (not a result). Round-1 client
     metrics differed only at about the 8th significant digit, for example
     weighted train loss 0.93726111 vs 0.93726112. Validation metrics matched
     to 6 decimals through round 2. After that the runs drifted apart:
     final (round-16) validation accuracy was 77.48% in v1 and 76.90% in
     the check.
   - *Interpretation (inferred, one pair).* Rounding-level differences grow
     chaotically to a few tenths of a pp over 16 rounds. This execution
     noise is present in v1 too, through arrival order, and W3's residual
     and run-seed terms absorb it. It is a property of the pipeline, not of
     the rerun. The rerun cells carry the same kind of noise as the v1
     cells, with no new systematic source. The W3 analysis treats all 90
     cells alike; this note is its only record of the split between v1 and
     rerun cells. One pair does not estimate the size of this noise.
   - *Rerun attempt 2 stalled (measured).*
     - `20261209T_w3_adapter_seed_v1_rerun1` ran with 10 actors. Its first
       new cell (`dynamic … as104`/`s2041`) stalled in round 13: no client
       answered within the 300 s round timeout, against about 12 s per
       round normally. The machine was then at about 64 of 67 GB committed.
       But the Windows System log shows Modern Standby entries at
       03:53–03:57 and 04:03–04:09 local time, the window of that run. The
       stall was most likely the machine sleeping, not memory [inferred].
       That cell's retry completed and is a valid record.
     - The sweep was stopped at the start of the next cell. The chain
       wrote `w2_not_run.json` ("W3 incomplete") into that sweep directory.
   - *Rerun attempt 3.* It continues under sweep run id
     `20261209T_w3_adapter_seed_v1_rerun1b`, with the same spec
     (`w3_adapter_seed_rerun1.toml`) and `reuse = "code"`. It uses
     `--num-cpus 4` with `OMP_NUM_THREADS=1`: 5 actors, each still single
     threaded, so clients run in two waves per round. A new run id keeps
     the stopped cell's tag from being overwritten. W2 runs with the same
     settings.
   - *Rerun attempt 3 died in standby (measured).*
     - The machine was in Modern Standby from 04:12 to 07:11 local time
       (System log). Round 14 of attempt 3's first cell (`ffa r8 as106`/
       `s2040`) spanned that window.
     - On wake, Ray's node died ("dashboard_agent failed and raylet
       fate-shares with it"), and the chain process ended with the Claude
       session. No cell of `…_rerun1b` completed.
   - *Rerun attempt 4.* Same spec and runtime settings, under sweep run id
     `20261209T_w3_adapter_seed_v1_rerun1c`, with the session holding the
     machine awake. The spec's header comment still shows `--num-cpus 2`
     and the `rerun1` run id; this note supersedes it.
   - *Attempt 4, one Ray start-up failure (measured).* At 06:39 UTC the
     first attempt of `dynamic … energy as109`/`s2041` failed before any
     client ran. Ray's `runtime_env_agent` could not bind its local port
     (`OSError` WinError 10048, address already in use), and the raylet
     fate-shares with it. No power events were logged in the preceding 3
     hours, and committed memory was about 39 GB. The engine's retry
     (`…_retry1`) started 20 s later on a fresh Ray session. The failed
     directory is kept unchanged and is not used.
   - *CPU contention during attempt 4 (reported by the Novelty session,
     recorded 2026-12-09).*
     - Novelty's v1 synthetic check (`n1_rank_noise_synthetic.py`) ran from
       2026-12-09 03:40 to 03:55 UTC as 6 single-thread numpy workers on the
       shared venv's Python (nothing was installed). It overlapped rerun1c.
     - Novelty reports checking that `cells.csv` has no failed or timeout
       rows, that cell starts stayed about 8 min apart, and that the earlier
       W3 failures predate its run. This session has not independently
       timed that window.
     - Accuracy fields are unaffected: client computation does not depend on
       wall-clock time beyond the arrival-order rounding already described.
     - Wall-clock fields of rerun1c cells (for example `noise_seconds` and
       round durations) may be inflated. They are not used for any cost or
       timing claim. Rerun timing is in any case not comparable with v1's,
       because the actor count changed (20 → 5).

## Revision history

- **Revision 2 (2026-12-08, before any run).**
  - W3 now runs first, with 10 adapter seeds instead of 5 (df 9 instead of
    4) and a `head_only` anchor.
  - The W3 interpretation is now operational: detectable, negligible and
    inconclusive are defined, and the bootstrap model and RNG seed are
    fixed.
  - W2 is now gated on W3's measured norm shares, clip binding and `B` gain.
  - W2's SE claims are restated as evaluation-noise lower bounds, with the
    family-wise selection rate given.
  - W2 gains a tuned-joint-`C` control stage, and its seeds moved from
    2030–2033 to 2050–2053 to avoid C1's 3090 seed set.
  - W2 is scoped as a clip split under a noise model, not a DP claim.
  - New diagnostics: `mean_preclip_adapter_sq_share`; no-DP runs also log
    `mean_preclip_update_norm` and `clients_over_clip`.
  - Sources: the integrity-auditor BLOCK (W2 SE misquote, W3 interpretation)
    and a peer critique (gating, power, scope, confound control).

- **Revision 3 (2026-12-08, before any run).**
  - The W3 bootstrap is replaced by the exact F relation. The bootstrap from
    truncated estimates could license pooling when `σ̂²_a` truncated to 0.
    "Detectable" is now the F test, "negligible" uses a conservative upper
    bound on `σ_a`, and the power note is added.
  - FFA r = 8 is the primary variant; the others use Holm.
  - The gate, the W3 analysis and the W2 control falsifier are scripted in
    `scripts/w2w3_decisions.py`, which replaces `scripts/w2_gate.py`. The
    gate checks that the manifest is finished and that all cells share one
    code fingerprint.
  - The ε = 8 evidence is restated as the single-seed P0 pilot. The 3% rate is
    qualified. The timing source is corrected. The C1 result is added as
    context.
  - Source: the integrity-auditor BLOCK on revision 2.

- **Revision 4 (2026-12-08, before any run).**
  - W2 gains the `lr_control` stage, using the new `head-lr-multiplier` key
    (default 1.0, the original single-group optimizer). The `control` rule
    now applies both falsifiers.
  - `gate` requires only the FFA r = 8 cells and the anchor to be complete.
    The other two variants are not needed for it.
  - Records with missing keys are now filled from frozen legacy values, not
    live defaults (CHANGELOG). This is engineering, with no effect on any
    decision here.
  - Source: a peer follow-up (learning-rate confound, default drift) and
    the third audit's non-blocking notes.

- **Revision 5 (2026-12-08; W3 running, before any W2 run).**
  - The control levels are now chosen on the selection seed 2050, through
    the new stages `c_select` and `lr_select` (6 runs). Before this, the
    best level was taken on the confirm seeds, which biased the controls
    upward.
  - The control verdicts are now paired 90% CIs with a 0.5 pp
    non-inferiority margin and an explicit "inconclusive" outcome, instead
    of a bare 0.5 pp difference of means (about 1 SE). A precision note is
    added.
  - Only the W2 spec and `scripts/w2w3_decisions.py control` changed. W3,
    the gate and `src/` are untouched, so the running W3 sweep and its code
    fingerprint are unaffected.
  - Source: a peer critique (selection asymmetry and an underpowered margin
    in the learning-rate control).
  - **What had been seen of W3 when this was written:**
    - round 1 of one W3 run (FFA r = 8, adapter seed 101, run seed 2040):
      head norm 12.58, adapter norm 11.52, adapter squared share 0.45,
      joint norm 17.08, 10 of 10 clients over the clip;
    - the dependency versions and `code_sha256` of three W3 runs.

    No W3 accuracy and no W2 data had been seen. Revision 5 does not touch
    the gate.

## Appendix: default `A` draw check (2026-12-08)

The script below was run with the venv Python (`-I`), once with the
pre-change `src/` and once with the patched `src/` as its argument. Both
printed `4ca0a4eee0207e1eb3f42e7dffc86857f91af44ff92af7c2089165715c8a83e7`
[measured]. The hash depends on the torch build, so it is a record of this
check, not a portable fixture.

```python
import sys, hashlib
sys.path.insert(0, sys.argv[1])
from lightdp_fl.adapters.resnet import ResNetAdapterClassifier
h = hashlib.sha256()
for rank, train_a in ((2, False), (8, False), (8, True)):
    m = ResNetAdapterClassifier(rank=rank, alpha=16.0, seed=2040, train_a=train_a,
                                use_pretrained=False)
    for k, v in m.state_dict().items():
        h.update(k.encode()); h.update(v.cpu().numpy().tobytes())
print(h.hexdigest())
```

## Results

*None yet.*
