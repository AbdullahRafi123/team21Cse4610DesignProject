# Experiment protocol: N1 — rank–noise crossover law

**Status:** Draft (2026-12-09). Integrity audit: APPROVE, 2026-12-09
(third round). After that, it was revised for the Novelty review: S3, the
testability risk, and the related-work and novelty wording. On QA's
review, S3 was split. The user decided to add a clip-manipulation arm
(2026-12-09), then to make it a split `B` clip instead of a quarter clip
(2026-12-10). QA's fixes to S3 and the arm (S-based contrast, per-round
β, energy weights, Δβ in the primary prediction) and Novelty's prior-art
narrowing were applied on 2026-12-10. Integrity re-audit: BLOCK, then
APPROVE, 2026-12-10, with its last notes applied. QA: no objections.
Not approved to run, not launched.
**Owner:** team 21 (drafted by the Main session at the user's request)
**Created:** 2026-12-09
**Code revision:** 15c0d34 (drafting base; the run revision is fixed at approval)
**Protocol revision:** this file, draft revised 2026-12-10

**Scope of the user's go-ahead (2026-12-09).** The user approved moving the
main track to the crossover law (N1) and the B-only leakage audit (C4), and
asked for both pre-registrations to be drafted. This covers drafting only.
Every run, including the gates below, needs the user's approval before launch.

**Relation to C1 v3.** N1 uses the testbed and gates (b)–(f) and (h) of
[C1 v3](2026-12_c1_dp_aware_rank.md).
(See its section "C1 v3 — N ≈ 1000".)
Its fixed-rank grid replaces v3's "best fixed r screen". If both are
approved, they should run as one sweep, so that the fixed-rank arms are
shared rather than duplicated.

## Question and hypothesis

- **Research question.** In federated FFA-LoRA under client-level DP with a
  secure-aggregation noise model, does a per-column signal-to-noise ratio,
  measured before the evaluation runs, predict which fixed adapter rank gives
  the best accuracy? And does it predict better than any constant rank?
- **Why this question.**
  - Published results disagree on whether a higher or a lower adapter rank
    helps under DP: DP-DyLoRA, LA-LoRA, FedSA-LoRA-DP, DP-FedLoRA,
    "LoRA provides DP by design", SDFLoRA [lit, from the Novelty ledger;
    re-read before citing].
  - A rank × ε interaction has been observed empirically (DP-LDMs,
    arXiv 2305.15759, record-level, diffusion) [lit, snippet only]. No paper
    found so far derives when a higher rank helps under client-level DP
    [lit search, two passes, Novelty ledger §3g item 8].
  - "DP erodes the rank gain" is already observed empirically:
    Yan et al., iP-FedLoRA, KDD 2026, doi 10.1145/3770855.3817914 [lit; read in full by the Novelty session, 2026-12-10; re-read before citing]. In their Table 1 (RoBERTa-base on QNLI, ranks 1/16/64,
    ε = 8/4/2) the drop from DP grows with rank, and at ε = 2 the three
    ranks are within 0.3 points. N1 does not claim to be first to observe
    it. What N1 adds is a predictive law (q_j and the crossover r̂), the
    noise-accumulation model, seeds and intervals, and the frozen-`A` plus
    head setting; none of these is in that paper.
  - Yu et al. 2022 (arXiv 2110.06500, §4.3) leave open why the size of the
    DP noise barely affects fine-tuning. They report no rank ablation under
    DP [lit, read by Novelty].
  - In this repository, the same per-coordinate noise variance cost
    0.11–0.73 pp at 1,024 records per client, but 1.7–5.2 pp at 45 records
    per client [measured, N = 10, 2 seeds, noise levels that are not
    privacy; C1 noise-probe results]. A law stated in σ² alone cannot fit
    both. It has to use the clean signal scale.
- **Base theory.** Li et al. 2022, "When Does Differentially Private Learning
  Not Suffer in High Dimensions?" (NeurIPS 2022, arXiv 2207.00160): the DP
  cost depends on how concentrated the gradients are, not on the raw
  dimension [lit, abstract and summary only; not read in full; verify
  before citing]. N1 applies that idea to the released adapter columns.
  It is not new theory of dimension-free DP.
  - **Mismatch, made testable (QA, 2026-12-09).** The rule below compares
    raw energies: every unit of noise energy in a column counts the same.
    Li et al. argue that noise in flat loss directions does little harm.
    If that holds here, the energy rule overstates the noise cost, and r̂
    is biased *low* [inferred]. This direction is pre-registered as
    secondary outcome S2.
- **Primary hypothesis (H-N1).** The rank rule r̂ (defined under Analysis)
  has lower mean regret across cells than the best constant rank.
- **Primary outcome and unit.** Regret in percentage points of test
  accuracy (the test split is evaluated once, at the validation-selected
  checkpoint, as the pipeline already does).
- **Secondary outcomes (descriptive, fixed now).**
  - S1, the crossover itself.
    - Across cells, the Spearman correlation between log Q(8, cell) and
      the observed best r.
    - The same correlation with Ā(cell, 8) − Ā(cell, 1).
    - Each has a permutation p (10,000 permutations of cells).
    - With 10 cells this is low-powered, so it stays descriptive.
  - S2, the bias direction. Among the cells where r̂ differs from the
    observed best r, count those with r̂ below it, with a two-sided sign
    test. The predicted direction is "below" in most such cells
    [inferred from Li et al.; not their claim].
  - S3, the clip-share scaling (QA's derivation, 2026-12-09 [derived,
    first-order, unverified]).
    - A client's pre-clip update has head energy h² and per-column `B`
      energy g², which do not depend on r when s and the `A` rows are
      fixed.
    - The joint clip scales the update by C/√(h² + r·g²). So for a client
      the clip binds on, d log S_j / d log r = −share_B(r), the adapter's
      squared share of the update. For an unclipped client it is 0.
    - Per-coordinate noise does not depend on r, so slope(log Q) =
      slope(log S) − slope(log R). The prediction covers only S_j. So S3's
      observed slope, and the contrast below, are taken on S, not Q
      (QA, 2026-12-10).
    - To first order, the clip route's predicted slope of log S against
      log r is −β·m (QA, 2026-12-10):
      - β = d log ‖B_preclip‖² / d log r. The derivation above assumed
        β = 1 (pre-clip `B` energy ∝ r). In general β − 1 is the per-round
        column-sharing slope of pre-clip energy, so β is measured, not
        assumed. If β ≈ 0, clipping adds no slope at all.
      - β − 1 is not used as the column-sharing route of the round-T S_j.
        That route also depends on how coherent `b` is across rounds, so
        it stays unknown [inferred; integrity audit note, 2026-12-10].
      - m is the clipped fraction times the adapter squared share,
        weighted over rounds by energy (defined below).
    - **Computing β and m (fixed now).** Both come from the clip-only
      predictor arms' round-level telemetry in `train_rounds.csv`. That
      telemetry is outside any DP claim and is never read from evaluation
      runs.
      - For round t of a run: f_t = `clients_clipped` / `active_clients`
        (the clip that acts; `clients_over_clip` is not used);
        s_t = `mean_preclip_adapter_sq_share`; a_t =
        `mean_preclip_adapter_norm`; u_t = `mean_preclip_update_norm`.
      - **Energy weight.** S_j is the round-T ‖b_j‖², so it accumulates
        every round's clipped delta. Rounds are weighted by an estimate of
        their post-clip `B` energy, w_t = a_t² · min(1, C / u_t)², not
        uniformly. In the 45-record telemetry (3 epochs, clip-only, seed
        2070), pre-clip `B` falls from 1.87 at round 1 to 0.07 at round 32.
        At C = 1 every client is clipped in rounds 1–8, and none after
        round 17 [measured, QA; checked by the integrity audit]. A
        uniform mean would understate the early, clipped rounds that
        dominate S_j.
      - **Primary estimator (fixed now; QA, 2026-12-10).** β can change
        over rounds (near-linear early, saturating late), so β is taken
        per round and weighted with the same energy weights as m:
        - β_t is the least-squares slope of log a_t² on log r across the
          four rank runs (r ∈ {1, 2, 4, 8}) of one seed, at round t.
        - m_β(r) = Σ_t w_t f_t s_t β_t / Σ_t w_t for each rank run, then
          averaged over r and both seeds.
        - The predicted slope is −m_β.
      - **Sensitivity (product form).** m(r) = Σ_t w_t f_t s_t / Σ_t w_t,
        averaged over r and both seeds; β is the least-squares slope of
        log Σ_t a_t² on log r, averaged over both seeds. The predicted
        slope is −β·m. Reported next to the primary value. The two differ
        when β varies over rounds, because β here is unweighted and
        dominated by early pre-clip energy.
      - **Approximation.** The telemetry holds round means, not per-client
        values. So f_t · s_t stands in for the client mean of
        (clipped × share), and w_t is built from round means. This assumes
        the share does not differ between clipped and unclipped clients
        within a round [inferred]. Per-client export would remove it. It
        would need a src change and is not proposed here.
      - a_t is the round mean of client norms, so a_t² is not the mean of
        ‖B‖² over clients. β_t is unbiased only if the dispersion of client
        norms does not depend on r [derived, QA, 2026-12-11].
    - The observed slope is computed per predictor seed: the
      least-squares slope of log S̃_seed(r) on log r, where S̃_seed(r) is
      the median of S_j(r) over all columns of all five layers of that
      seed's clip-only arm. The mean of the two per-seed slopes is
      reported. A median pooled over both seeds is used only in figures.
      The slope of log Q is reported as secondary, also per seed.
    - It is the sum of two routes:
      - the clip route above;
      - a column-sharing route. With more columns, steps in weight space
        grow roughly in proportion to r, so each column takes a smaller
        share of the needed change. This route ranges from about 0
        (gradient-limited) to about −1 (converged to a fixed target), is
        unknown here, and is present at any clip [QA, inferred].
    - **Absolute prediction, descriptive (Novelty, 2026-12-10 [derived,
      unverified]).** Taking β − 1 as a first-order stand-in for the
      column-sharing route gives slope ≈ (β̄ − 1) − m_β at each clip level
      (and the product form (β − 1) − β·m), with β̄ as defined for the
      split-arm contrast. It is reported against each
      clip level's observed slope, with no verdict. Caveat: β comes from
      per-round pre-clip norms, while S_j is the accumulated round-T
      weight, so cross-round coherence is ignored. The absolute check is
      therefore weaker than the contrast, where part of that error cancels
      between clip levels [derived, first-order].
    - Without that stand-in, the two routes cannot be separated at one clip
      level. At 45 records the clip
      route predicts only about −0.05·β with 3 local epochs and −0.007·β
      to −0.009·β with 1 epoch, in the product form (energy-weighted m_f
      of 0.053–0.055 and 0.0065–0.009, seeds 2070–2071) [estimated, QA,
      round means, 2026-12-10; m_f recomputed by the integrity audit]. The
      primary m_β has not been estimated yet. So at gate (f)'s clip, S3 is
      reported as the clip-route prediction plus a residual: descriptive,
      with no "consistent" label.
    - **The clip-share piece is tested as a contrast across clip levels**,
      where the column-sharing route roughly cancels. That uses the
      split B-clip manipulation arm, added at the user's decisions on
      2026-12-09 and 2026-12-10. Its design and verdict rules are in
      "Split B-clip arm" below.
    - Caveat: the clip route ignores cross-round coherence of `b`, and the
      dynamics change as the per-column step shrinks.
  - Regret under selected validation accuracy.
  - Sensitivity of the rule to its threshold (0.5 and 2 instead of 1).
  - The measured clip-binding fraction (`clients_clipped`; for the split
    arm, `clients_adapter_clipped`) against how Q(r) changes with r (see
    "Mechanism notes"). `clients_over_clip` is not used: it is written
    only on `no_dp` rows, and every N1 predictor arm is `smpc_dp`.
  - The same analysis for standard LoRA (trained `A`), if the cost pilot
    allows it. It is descriptive only: the rule was not derived for a
    trained, noised `A`, and the `A`-norm cancellation in Predictor step 4
    does not hold there.
- **Confirmatory or exploratory.** Confirmatory for H-N1 once approved.
  Everything labelled descriptive stays exploratory.
- **Federated algorithm.** Client-local momentum SGD on the head and the
  adapter `B`. Clients clip their joint update to `client-update-clip`, and
  the server forms the uniform mean of participating updates plus Gaussian
  noise. The mean uses the idealized SMPC-DP noise model (`smpc_dp`). This
  is not example-weighted FedAvg (RESEARCH_STANDARDS §4).

## Methods

- **Testbed (from C1 v3).** CIFAR-10 at 64 px. A frozen ImageNet ResNet-18
  supplies cached layer3 activations. FFA-LoRA sits on the five layer4 convs
  (`B` is 512 × r per conv), plus a linear head. IID split, δ = 1e-5,
  T = 32 rounds, `fraction_fit` = 1, Cmax = Smax = 1, sensitivity 2C,
  batch size 32.
  - lr, local epochs and the clip C are fixed by v3 gate (f), which N1
    extends to both regimes: its pre-written rule is applied separately at
    about 45 and about 150 records per client.
  - If gate (f) picks C ≠ 1, the accountant table is recomputed before any
    predictor run.
- **Two data regimes.** N = 1000 (about 45 records per client after the 10%
  holdout) and N = 300 (about 150 records per client).
- **Noise grid.** SMPC-DP at ε ∈ {1, 2, 4, 8, 16}, plus clip-only
  (ε = 1e9) predictor arms.
  - Every ε is reported as a noise level, as σ² per coordinate from
    `aggregate_noise_variance()`. It becomes a privacy statement only after
    v3 gate (e), the accounting review.
  - Extension rule, fixed now.
    - S(r) does not depend on ε. So r̂ is monotone in σ² if R_cell·Σσ²
      grows with σ² [inferred]. This is checked on the predictor arms
      before the rule is applied. If V_cell does not grow with σ² within a
      regime, the extension rule is not applied to that regime, and the
      violation is reported.
    - If r̂ takes the same value at every ε of a regime, extend that
      regime's grid:
      - r̂ = 8 at every ε: halve the smallest ε;
      - r̂ = 0 at every ε: double the largest ε;
      - a constant interior r̂ (1, 2 or 4): the σ² span is too narrow, so
        add one step in each direction. That counts as one extension.
    - Extend at most twice per regime.
    - Decide only from predictor arms, before any evaluation run starts.
    - Each new ε cell gets its own noisy r = 8 predictor arm on both
      predictor seeds: 2 runs per new cell.
    - Precedence: extensions count against the budget. An extension runs
      only if the budget the cut order allows still covers that cell's
      evaluation runs. If ε = 16 has been cut, no extension above ε = 8
      runs.
  - If, after extension, r̂ takes one and the same value in every cell of
    every regime, the crossover is untestable here. This is decided from
    predictor arms only, before any evaluation run, and reported as the
    result. The evaluation stage then does not run.
  - If r̂ is constant within each regime but differs between regimes,
    H-N1 is still tested.
- **Arms per cell.** Fixed rank r ∈ {0, 1, 2, 4, 8}, where r = 0 is
  `head_only` (`B` stays zero, only the head is uploaded).
  - `lora-alpha` scales with rank (α = 2r, so s = α/r = 2 at every rank).
    W3 kept α = 16 fixed, which gave r = 2 a 4× larger scaling, and 8 of 30
    r = 2 runs diverged [measured, W3; cause inferred]. Fixing s across
    ranks removes that confound.
  - α = 2r keeps r = 8 at α = 16, so r = 8 results stay comparable with
    C1, W3 and the noise probes.
  - Standard LoRA at the same ranks is a secondary family, run only if the
    cost pilot leaves budget. Its `A` is trained, so its columns are not
    exchangeable, and the rule may behave differently.
- **Threat model.** Not a privacy study. ε values are accountant outputs
  under this repository's calibration. SMPC is idealized and LightDP is not
  used here. Plaintext telemetry (pre-clip norms, clip flags) is outside any
  DP claim (C1 v3, "Telemetry"). The predictor reads only predictor-run
  artefacts, never in-run telemetry of evaluation runs.
- **Model and data assets.** torchvision ResNet-18 ImageNet weights;
  CIFAR-10 (Krizhevsky 2009). Cite both as in RESEARCH_STANDARDS §4.
- **Split and selection rule.** A central, class-stratified 10% holdout
  of the CIFAR-10 training set, drawn before the partition into clients
  (`data.py`, `_train_validation_indices`; corrected 2026-12-10 from "per
  client"). The server holds it, and no client's records are in it. The
  checkpoint is selected by `selected_validation_accuracy`, and the test
  split is evaluated once, on that checkpoint.

## Predictor (measured before any evaluation run)

All predictor quantities come from runs on **predictor seeds**. No
evaluation seed is used. They are written to a JSON file in the predictor
sweep directory and committed before the evaluation sweep starts.

**Which weights are read.** Every `B` in the predictor is the round-T
global `B`, read from `checkpoints/fedavg_server_checkpoint.pt` after
asserting that its `round` equals T.
- `final_model.pt` is **not** used. The server saves the
  validation-selected model under that name (`server_app.py`, final
  round).
- Reading it is what corrupted the C1 noise probe's R values (integrity
  audit, 2026-12-09; see the C1 protocol's correction note).
- The probe script must be changed to read the round-T checkpoint, with
  focused tests, before any predictor run. This is a gate.

1. **Clean column energy.** For each regime and each r ∈ {1, 2, 4, 8}, run a
   clip-only FFA arm (ε = 1e9, clipping on) on 2 predictor seeds. Take each
   column's round-T energy S_j(r) = ‖b_j‖².
2. **Noise memory.** For each cell (regime, ε), run one noisy FFA r = 8 arm
   on the same predictor seeds. Compute R from it with the probe's
   definition: the net excess energy over the summed variance, against the
   clip-only arm of the same seed and rank. The predictor script computes
   it, because the probe script handles only ε ∈ {1e4, 1e3}. This is v3
   gate (c)'s noisy arm, extended to every ε.
   - Assumption: R measured at r = 8 holds at every r. R only scales Q, so
     an error in R matters only near Q ≈ 1. The 0.5 and 2 threshold
     sensitivity already covers errors up to 2×.
   - Check (fixed now): run a noisy r = 1 arm at ε = 4 in each regime, on
     both predictor seeds (4 runs). Pass if R(1)/R(8) ∈ [0.8, 1.25] in
     both regimes. The band is set a priori. The corrected round-T re-read
     of the C1 probes gives per-seed medians of R and R_vec of about
     0.95–1.01 in all three regimes (C1 protocol, correction note), so the
     band is wide relative to that.
   - If the check fails, R is measured at r ∈ {1, 2, 4} in every cell:
     3 ranks × 2 seeds = 6 runs per cell. That is 48 runs with ε = 16 cut,
     which pays for it, or 60 on the full grid, plus 6 per extension cell.
   - **Shrink rule (fixed now; QA, 2026-12-09).** If every cell's R
     (median over columns and both seeds) lies in [0.9, 1.1], set R_cell = 1
     in every cell, so that Q does not absorb seed noise from R. Otherwise
     use each cell's measured R. The noisy arms are run either way, since
     N = 1000 and N = 300 are unmeasured.
   - If the R check failed and R is measured per rank, the shrink rule is
     applied per rank: R_cell(r) = 1 for every cell if all of that rank's
     cell values lie in [0.9, 1.1].
3. **Accumulated noise per coordinate.** V_cell = R_cell · Σ_t σ²_t, where
   σ²_t is `aggregate_noise_variance()` for round t, as in the probe's
   `accumulated_noise`.
4. **Per-column SNR.** q_j(r, cell) = S_j(r) / (d_out · V_cell), with
   d_out = 512.
   - The denominator is the expected noise energy in one `B` column after T
     rounds.
   - `A`'s row norm cancels, because signal and noise in a column share the
     same `A` row.
   - This is the debiased rule's comparison, with the measured R in place
     of the coded random-walk sum.
5. **Cell SNR.** Q(r, cell) is the median of q_j over all columns of all
   five layers and both predictor seeds.

**The rule (fixed now).**
- r̂(cell) = max{r ∈ {1, 2, 4, 8} : Q(r, cell) ≥ 1}.
- If no r qualifies, r̂ = 0 (`head_only`).
- The threshold 1 means "signal energy equals noise energy". It comes from
  the energy comparison in the Novelty ledger's §2 sketch [derived,
  unverified].
  - It is not ScreeNOT's optimal threshold, and no optimality is claimed.
  - It is not tuned. The thresholds 0.5 and 2 are a sensitivity analysis
    only.
- **Predictor spread.** For each cell, report Q from each predictor seed
  separately. Flag the cells where r̂ differs between the two seeds. Those
  cells' predictions are fragile, but they stay in the primary analysis.

**Mechanism notes [inferred, untested; for the write-up, not part of the
test].**
- With a random frozen `A`, the columns of `B` are exchangeable. Without a
  binding clip, the per-column signal and noise both scale with the number
  of columns. So within one r, the rule tends toward all-or-none (Novelty
  ledger §2, step 5).
- Q(r) can still fall as r grows, by two routes:
  - The joint clip binds. The clip norm is then shared by more
    coordinates, while the noise energy grows with r.
  - More columns fit the same loss, so each column carries less signal.
- The design measures Q at every r instead of modelling it. Secondary
  outcome S3 checks whether the fall in Q follows the clip-share slope.
- **Testability risk [measured at N = 10, seed 2070, clip-only arms;
  consequence inferred].** At 45 records per client, which is v3-like,
  the clip binds on few clients, and `B` is a small part of the update:

  | Clip-only arm | Median over rounds of round-mean pre-clip norm | Clients clipped | Median adapter squared share |
  | --- | --- | --- | --- |
  | 45 records, 3 epochs | 0.60 | 36% | 0.10 |
  | 45 records, 1 epoch | 0.68 | 16% | 0.035 |
  | 1,024 records | 6.3 | 100% | 0.42 |

  - So at N = 1000, the clip route alone would leave Q(r) nearly flat in
    r, and r̂ all-or-none. That is a prior only. S_j can also fall with r
    without any clipping, when more columns share the same useful update.
  - Testability is determined by the predictor stage's Q(r), through the
    existing "untestable" rule, not by the clip share.
  - Gate (f)'s clip therefore decides testability. The clip is still
    fixed on validation utility only, by gate (f)'s rule. It must never be
    chosen to make the law testable.

## Split B-clip arm (S3 test)

Added 2026-12-09 and its clip replaced 2026-12-10, both at the user's
decision.

A declared manipulation, not a tuning arm. It exists only to test S3's
clip-share slope. Its runs never enter r̂, the regret analysis, the power
calculation for n, or the evaluation stage. Gate (f)'s clip is still
chosen for validation accuracy, never for testability.

The user's decisions change the design only. The arm's clip rule, ranks,
seeds, regimes and ε are fixed below, before any predictor run. Launching
it is part of the predictor stage. It goes through the same gates and
needs the user's separate go-ahead.

- **History.** The arm first used a joint clip of C_f / 4. QA's rough
  check from the N = 10 runs (round means only) put that contrast at about
  0.05·β with 3 local epochs and 0.024·β with 1 epoch at 45 records
  [estimated, QA, 2026-12-10], at or below the "too weak" cut. The Novelty
  session proposed a split clip of `B` instead. The user chose to replace
  the quarter clip with it (2026-12-10).
- **Clip (fixed now).** `clip-groups = head_adapter` with
  `head-clip-fraction` f = 0.99, at gate (f)'s total clip C_f.
  - The code splits the bound so that the squared group bounds sum to
    C_f² (`group_clip_bounds` in `training.py`). So the `B` bound is
    C_B = C_f·√(1 − f) = 0.10·C_f, and the head bound is
    C_f·√f ≈ 0.995·C_f. The head is clipped almost as before; only `B`
    is clipped hard.
  - The split follows the α-split of Luque, López & Sant 2026 (arXiv
    2609.11762; squared bounds sum to C², sensitivity unchanged) [lit;
    abstract page read in full and the HTML to about 40k of 64k
    characters by QA and Novelty, 2026-12-10; re-read before citing].
    The construction is theirs, not N1's.
  - A second prior split clip: the "matrix-wise DP" of Yan et al., iP-FedLoRA, KDD 2026, doi 10.1145/3770855.3817914 [lit; read in full by the Novelty session, 2026-12-10; re-read before citing] gives each
    LoRA matrix (`A` and `B` separately) its own clip threshold, set
    adaptively from the momentum of past noisy updates, with noise
    proportional to the threshold. Neither paper studies how rank changes
    the value of the split.
  - The fixed f = 0.99 arm tests the mechanism. It is not a proposed
    method, which is why it is not adaptive.
  - Why f = 0.99: at 45 records, pre-clip `B` falls from about 1.87 at
    round 1 to 0.07 at round 32, and the early rounds dominate S_j
    [measured, QA, round means, seed 2070]. A `B` bound of 0.10·C_f sits
    below the pre-clip `B` norm through the rounds that carry most of the
    energy, so the `B` clip should bind on most clients there [inferred].
    QA's rough estimate of the contrast is about 0.5·β to 0.8·β
    [estimated, QA, round means]. The prediction does not rely on this:
    it uses the arm's own measured telemetry.
  - f is fixed by this rule only, never by results.
  - `head_adapter` is accepted only for private methods (`config.py`
    rejects `no_dp`). So the arm's clip-only runs are `smpc_dp` at
    ε = 1e9. To keep the two clip levels comparable, the gate-(f) clip-only
    arms used in the contrast are also `smpc_dp` at ε = 1e9.
  - The sensitivity is unchanged (2C_f), since the group bounds keep the
    joint bound. Gate (b) still confirms the ε = 4 accountant entry for
    this configuration before it runs.
- **Arms, per regime, on both predictor seeds.** The (seed, adapter-seed)
  pairs are the same as in the gate-(f)-clip predictor arms, so the two
  clip levels are paired.
  - Clip-only (`smpc_dp`, ε = 1e9) FFA at r ∈ {1, 2, 4, 8}: 8 runs.
  - Noisy FFA at ε = 4 and r ∈ {1, 2, 4, 8}: 8 runs. R is measured at every
    rank here, so that a rank-dependent R under the split clip cannot pass
    for a slope change. The shrink rule of Predictor step 2 is applied to
    these four values. Since the primary contrast uses only the clip-only
    arms, these 8 runs serve only the secondary Q contrast and the R check.
  - That is 16 runs per regime, 32 in all.
- **What is claimed [derived by QA, corrected by the integrity audit
  2026-12-10; first-order, unverified].** Under the split clip, a client
  whose `B` part is clipped uploads a `B` update of fixed norm C_B, so its
  per-column energy is about C_B²/r: a total slope of −1 against r,
  whatever β is. An unclipped client's slope is β − 1, so relative to it
  the clip route contributes −β. Under the joint clip, a clipped client's
  slope is (β − 1) − β·share_B.
  - Exchangeability of the columns holds in expectation over `A` draws,
    not within one run. The `A` draw is about 52% of run variance in W3
    (σ²_a / total ≈ 0.52, C1 "Seed design") [measured, N = 10, no DP;
    the W3 write-up is not yet audited].
    Taking the median over all columns of all five layers is what makes
    it approximately hold.
  - The claim concerns the slope of the per-column signal energy S (and
    so of log Q while R does not vary with r), nothing more. The
    candidate-novel part is the clip term.
- **Contrast, per regime.**
  - Observed (primary, from the clip-only arms): per predictor seed,
    Δslope_obs,seed = slope_seed(split) − slope_seed(C_f). Each slope is
    the least-squares slope of log S̃_seed(r) on log r over
    r ∈ {1, 2, 4, 8}, with S3's per-seed column median. The mean
    Δslope_obs is the mean of the two per-seed values. No R enters, so
    both sides are treated the same.
  - Secondary (at ε = 4): the same per-seed contrast on log Q_seed, the
    median of q_j over that seed's columns. Q at C_f comes from the main
    predictor's ε = 4 cell; Q under the split clip is computed the same
    way from the arm's runs. The C_f side uses R from r = 8 (with the R check),
    while the split side measures R at every rank, so this contrast can
    carry an R(r) trend that the prediction does not include.
  - **R check (fixed now).** The least-squares slope of log R on log r
    over the split arm's four noisy ranks, per regime, is reported. If its
    magnitude exceeds 0.1, the Q-based contrast is flagged as R-affected.
    The flag does not change the S-based verdict.
  - Predicted (primary; QA, 2026-12-10):
    Δslope_pred = (β̄_split − β̄_f) − (m_β,split − m_β,f).
    - The first term is the change in the column-sharing route, measured.
      It is the trajectory change the split clip causes (the early `B`
      shrink in the caveats), measured rather than assumed to cancel.
    - β̄ = Σ_t w_t β_t / Σ_t w_t at each clip level, with the same w_t as
      m_β, averaged over r and both seeds.
    - m_β,f is S3's primary estimator at C_f ("Computing β and m").
    - m_β,split uses the same per-round β_t, from the split arm's own
      clip-only runs, with f_t^B = `clients_adapter_clipped` /
      `active_clients` in place of f_t · s_t, and weight
      w_t = a_t² · min(1, C_B / a_t)². No share term enters, because only
      the `B` clip acts on `B`.
    - Sensitivity 1, clip term only: −(m_β,split − m_β,f). This assumes
      the column-sharing route cancels (β̄_split = β̄_f).
    - Sensitivity 2, product form: (β_split − β_f) − (β_split · m_split −
      β_f · m_f), with S3's product-form β and m at each clip level.
    - Δβ = β̄_split − β̄_f is reported on its own.
    - Caveat: β_t comes from per-round client pre-clip norms, while S_j
      is the accumulated round-T global `B`. Cross-round and cross-client
      coherence can differ, so the Δβ term is first-order [derived].
    - The round-means approximation of S3 applies here too.
  - The "manipulation too weak" cut applies to the clip part,
    |m_β,split − m_β,f|, so that a large Δβ alone cannot pass it.
- **Verdict per regime (fixed now; the bands are set a priori, not
  derived).**
  - **manipulation too weak**: |m_β,split − m_β,f| < 0.03. The split clip
    did not change the clip route enough to test. No further label.
  - **unresolved**: the two seeds' Δslope_obs differ by more than
    |Δslope_pred|. The seed spread exceeds the predicted effect.
  - **consistent**: both seeds' Δslope_obs have the sign of Δslope_pred,
    and the mean Δslope_obs lies between 0.5 and 2 times Δslope_pred.
    The factor 2 matches the threshold sensitivity.
  - **inconsistent**: otherwise.
  - The rules are applied in this order, once with the primary
    Δslope_pred and once with sensitivity 1 (clip term only). Each pass
    uses its own prediction in the "unresolved" and "consistent" rules.
  - **route-sensitive**: if the two give different verdicts, the result
    is labelled route-sensitive and both verdicts are reported. Neither
    is chosen.
- **Caveats [inferred].**
  - The column-sharing route need not cancel. The primary prediction
    measures its change as Δβ, but only to first order. The `B` clip
    shrinks early `B` steps, which changes the trajectory. At C_f = 1, round 1's
    pre-clip `B` of 1.87 is cut to C_B = 0.10, about 19× [derived]. The
    C_f arm already clips round 1 (mean update norm 5.37), cutting `B` to
    about 0.35, so the extra shrink relative to the comparison arm is
    about 3.5× [derived, round means, seed 2070]. That may move the
    column-sharing route toward its gradient-limited end (about 0), so the
    two routes may not cancel. Where Δβ misses part of that change
    (coherence), an "inconsistent" or "route-sensitive" result is
    ambiguous between the two routes. It is reported as such.
  - Two seeds per regime is a small sample. "Consistent" is descriptive
    support for the mechanism, not confirmation. S3 stays secondary.

## Planned runs

| Stage | Arms | Seeds | Runs (base grid) |
| --- | --- | --- | ---: |
| Predictor: clip-only | 2 regimes × r ∈ {1, 2, 4, 8} | 2 predictor seeds | 16 |
| Predictor: noise memory | 2 regimes × 5 ε × FFA r = 8 | 2 predictor seeds | 20 |
| Predictor: R check | 2 regimes × ε = 4 × FFA r = 1 | 2 predictor seeds | 4 |
| Split B-clip arm: clip-only (`smpc_dp`, ε = 1e9) | 2 regimes × r ∈ {1, 2, 4, 8}, f = 0.99 | 2 predictor seeds | 16 |
| Split B-clip arm: noisy | 2 regimes × ε = 4 × r ∈ {1, 2, 4, 8}, f = 0.99 | 2 predictor seeds | 16 |
| Evaluation | 2 regimes × 5 ε × r ∈ {0, 1, 2, 4, 8} | n evaluation seeds | 50·n |

- **Seeds.**
  - Predictor seeds and evaluation seeds are disjoint.
  - Each run uses its own (seed, adapter-seed) pair, both varied, as W3
    requires (C1 v3, "Seed design").
  - Evaluation runs are paired across ranks within a cell: the same seed
    and adapter-seed at every r.
- **n.** At least 5. The final n comes from a power calculation for the
  paired rank contrast within a cell. It is fixed before the evaluation
  sweep.
  - SD input: the pooled residual SD of test accuracy over the predictor
    runs. Residuals are taken from each predictor cell's mean, so with
    2 seeds each cell gives 1 df.
  - Compute the pool separately for the clip-only arms (8 cells, 8 df) and
    the noisy arms (12 cells, 12 df). Noisy arms are expected to vary more.
    Use the larger SD, inflated to its one-sided 95% upper bound.
  - The split B-clip arm is excluded from this pool.
  - W3's 0.64 pp is a no-DP, N = 10 figure and is not reused.
- **Budget.** Unknown. v3 gate (d), the one-round cost pilot at N = 1000,
  decides between this laptop's CPU and the lab RTX 3090. The base grid
  at n = 5 is 322 runs, of which 32 are the split B-clip arm.
- **Cut order if the budget forces it (fixed now).** First drop ε = 16.
  Then drop standard LoRA (not in the base-grid count). Then drop
  N = 300, together with its half of the split B-clip arm.
- **Failures.** The sweep engine handles them (`docs/SWEEPS.md`):
  - A failed cell is retried within the spec's `retries` under a `_retryN`
    tag.
  - A cell that still fails makes its stage `incomplete`, and dependent
    stages are skipped.
  - Every failure is listed in the results.
  - A run that diverges (NaN validation loss) completes, so it is kept. It
    scores the accuracy it reached and is not excluded.
  - **Diverged predictor runs (fixed now; QA, 2026-12-11).** A predictor
    run whose round-T `B`, telemetry or noise sum is non-finite stops the
    predictor script with "incomplete", naming the run. Its predictor seed
    is then replaced in that regime: a new (seed, adapter-seed) pair, run
    for every predictor arm of that regime that used the old pair (so the
    arms stay paired), recorded as a deviation. These reruns need the
    user's approval. If a replacement pair also diverges, the regime is
    blocked: it gets no r̂ and no evaluation runs, and this is reported.
  - **Missing evaluation cells (fixed now).**
    - If a run still fails after its retries, its (seed, adapter-seed)
      pair is dropped from every cell and rank, so the joint bootstrap
      stays fully paired.
    - The analysis runs if at least 4 pairs remain. With fewer, the verdict
      is "incomplete" and no Δ is reported.
    - Dropped pairs are listed.
- **Hyperparameter budget.** None beyond v3 gate (f). Ranks are not tuned
  per cell. That is the point of the study.

## Analysis plan

Script: `scripts/n1_crossover_analysis.py` (to be written and committed with
its SHA-256 recorded before the evaluation sweep). It reads only
`run_config.json`, `history.csv`, the final metrics, and the predictor JSON.

1. **Accuracy table.** Ā(cell, r) is the mean test accuracy over evaluation
   seeds, at the validation-selected checkpoint.
2. **Regret of a rule.** For a rule that picks r in each cell,
   Reg(cell) = max_r Ā(cell, r) − Ā(cell, picked r). Mean regret is taken
   over cells.
3. **Rules compared.**
   - the N1 rule r̂;
   - the best constant rank, chosen post hoc as the single r with the
     lowest mean regret. This favours the comparator;
   - always r = 8, the repository default;
   - always `head_only`.
4. **Primary statistic.** Δ = mean Reg(best constant) − mean Reg(r̂).
   - The max_r Ā term cancels, so
     Δ = mean over cells of [Ā(cell, r̂) − Ā(cell, r_const*)].
   - So there is no winner's-curse term. The only selection is the
     post-hoc choice of r_const*, which favours the comparator and makes
     the test conservative.
   - A seed bootstrap gives a 90% interval, with 10,000 replicates. Every
     cell and every rank uses the same set of evaluation (seed,
     adapter-seed) pairs.
   - So each replicate draws one resample of seed-pair indices and applies
     it jointly to all ranks and all cells. This keeps the pairing and the
     cross-cell correlation.
   - Ā, the argmax and the best constant are all recomputed inside each
     replicate.
   - The predictor is held fixed, because it comes from separate seeds.
5. **Verdict (fixed now).**
   - **supported**: the lower 90% bound of Δ is above 0;
   - **contradicted**: the upper bound is below 0;
   - **inconclusive**: otherwise.
   - **untestable in this range**: decided before evaluation, from
     predictor arms only, by the extension rule in Methods. In that case no
     evaluation stage runs.
   - **incomplete**: fewer than 4 complete (seed, adapter-seed) pairs
     remain after failures (see Failures). No Δ is reported.
6. **Multiple comparisons.** There is one primary test. S1, S2, S3
   (including the split B-clip contrast) and the sensitivity analyses are
   descriptive and labelled so.
7. **Planned figures.**
   - Accuracy against r per cell, ordered by Q(8).
   - Predicted r̂ and observed best r per cell.
   - Q(r) against r, with the clip-binding fraction marked.
   - S̃(r) and Q(r) against r at C_f and under the split clip, per
     regime, with the predicted and observed slopes.

## Not claimed

- No theorem. A derivation, a corollary or extension of Li et al. 2022,
  is a separate deliverable. It is unverified until QA and the Novelty
  session check it.
- No "reconciles the published conflict". At most, the rule *offers an
  explanation*: those papers' N, noise multipliers and signal levels cannot
  be extracted.
- Thresholding at the noise level is not new.
  - Koskela et al., arXiv 2610.31069, choose k from a privatized matrix at
    its noise edge [lit; id and title verified by the Novelty session,
    2026-12-09; not re-read here].
  - ScreeNOT gives the optimal hard threshold for a single matrix [lit].
  - "Noise grows with dimension while the clipped signal is fixed" is the
    textbook √D argument, which Yu et al. 2022 state.
  - "A shared joint clip dilutes one component's SNR, and a split clip
    whose squared bounds sum to C² fixes it" is already published at the
    component level: Luque, López & Sant, "Component-Aware Differential
    Privacy for Federated Multilingual Speech-LLMs", arXiv 2609.11762
    (SLT 2026) [lit; abstract page read in full and the HTML to about
    40k of 64k characters by QA and Novelty, 2026-12-10; the rest only
    as a summary; re-read before citing].
    - It is federated (Flower), with central DP at a trusted server,
      per-client clipping and LoRA rank fixed at 8. As far as read, it has
      no rank variation, no per-column or 1/r analysis, no frozen `A`, and
      no head/adapter split.
    - Its α-split is the same construction as this repository's
      `head_adapter` clip groups.
    - Yan et al., iP-FedLoRA, KDD 2026, doi 10.1145/3770855.3817914 [lit; read in full by the Novelty session, 2026-12-10; re-read before citing] is a second prior split clip (adaptive per-matrix thresholds)
      and prior empirical evidence that DP erodes the gain from rank. It
      has no per-column analysis and no predictive rule.
  - So the novelty, if any, is narrower still: the rank axis only. Does
    the choice between a joint and a split clip change how a higher rank
    pays under DP, through the per-column slope? (Clip route −β·share_B
    under the joint clip and −β·(clipped fraction) under the split clip;
    S3.) This is a candidate mechanism for the published conflict, not
    tested against those papers' settings. It is checked only through the
    split B-clip contrast, which is secondary and run on 2 seeds, so even
    a "consistent" result is descriptive support, not confirmation.
  - Related work to add, none of which pre-empts N1 per the Novelty
    session's search (ledger §3h; search-level only, re-read before
    citing):
    - FedHSIP (arXiv 2609.26091);
    - Fed-SB (arXiv 2502.15436);
    - DP-LAC (arXiv 2605.10272, snippet only).
  - Li et al. 2022 needs a full read before the write-up.
  - A Q1 venue will want a replication setting (a second dataset, or a ViT
    or text model). It is named later, not in this protocol.
  - Noise memory is not on that list. Read at the right checkpoint, the C1
    probes show summed-variance accumulation (R ≈ 1) in every regime
    measured [measured, N = 10, 2 seeds; C1 correction note, accepted by
    the integrity audit, 2026-12-09], so the textbook model applies.
  - Re-search the literature before any novelty claim (Novelty ledger §4).
- No result from N = 10 runs supports the law. They show only that the
  outcome depends on the data regime. They motivated the question and are
  not evidence for it.
- ε values are not validated guarantees until v3 gate (e) is passed.

## Gates before approval

- v3 gates (d), (e) and (h) are passed. Gates (b) and (f) are passed as
  extended here:
  - (b): the accountant table extended to ε ∈ {1, 2, 16} at both N, to
    every extension cell before it runs, and to ε = 4 under the split
    clip (f = 0.99);
  - (f): the regime rule applied at both records-per-client levels.
- v3 gate (c) is replaced by the predictor stage above, which is a
  superset of it.
- The noise-probe script reads the round-T server checkpoint, not
  `final_model.pt`. Done 2026-12-09 (`--b-source round_t`, the default).
  Focused tests written 2026-12-10 (`tests/test_c1_noise_probe_analysis.py`:
  checkpoint B in layer order, round assertion, ffa_lora-only, B shape,
  `--b-source` dispatch, summed σ²); they pass.
- **Predictor script.** `scripts/n1_predictor.py` is written, with focused
  tests, and its SHA-256 is recorded before the predictor sweep. It:
  - reads round-T `B` for every predictor arm, from
    `fedavg_server_checkpoint.pt` with the round asserted, as the
    corrected probe script does;
  - computes S_j(r), each cell's R, the R-check ratio, the shrink rule,
    the monotonicity check, q_j, Q(r, cell), r̂, the per-seed Q spread,
    the extension decision, and S3's predicted slope from the clip-only
    arms' telemetry (primary per-round m_β, and the product form β·m);
  - computes the split B-clip contrast (C_B, β_t and m_β per clip level,
    the S-based Δslope_obs, the Q-based secondary contrast, the R-slope
    check, Δslope_pred, and Δslope_obs per seed and mean) and its
    verdict per regime, with
    focused tests on synthetic inputs at each verdict boundary;
  - writes the predictor JSON.
- `scripts/n1_crossover_analysis.py` is written, with focused tests on
  synthetic tables: the regret, the bootstrap, and the verdict
  boundaries.
- QA checks the rule, the threshold and the verdict rules. The integrity
  auditor reviews this protocol (APPROVE/BLOCK).

**Gate status (2026-12-10).** The user approved the predictor stage
(72 runs; relayed by QA). It cannot launch until the gates above pass.
- Done, no runs needed:
  - (b) at C = 1: `scripts/n1_accountant_table.py` →
    `results/n1/accountant_table_clip1p0.json` [derived]. It covers SMPC at
    ε ∈ {1, 2, 4, 8, 16}, N ∈ {300, 1000}, m ∈ {N, N − 1}. The ε = 4 and 8
    rows reproduce the C1 v3 table. Under the split clip (f = 0.99) the
    bounds are 0.995 (head) and 0.10 (`B`), the joint bound is 1, and the
    sensitivity is 2, so the ε = 4 entry is the joint-clip entry (the
    server calibrates to 2C whatever the clip groups). Recompute with
    `--clip C_f` if gate (f) picks C ≠ 1, and add extension cells when
    proposed.
  - Probe-script tests (above).
  - `scripts/n1_predictor.py` with `tests/test_n1_predictor.py`, and
    `scripts/n1_crossover_analysis.py` with
    `tests/test_n1_crossover_analysis.py`, written 2026-12-10. The tests
    use synthetic inputs, hit each verdict boundary, and include one
    end-to-end predictor sweep with closed-form R, Q, r̂, β and slopes.
    They pass. The SHA-256 values are recorded after QA's review, before
    the predictor sweep.
  - (b) also at C ∈ {0.5, 2} for gate (f)'s grid
    (`results/n1/accountant_table_clip0p5.json`, `..._clip2p0.json`);
    σ² scales exactly with C².
  - (e), reviewed below; it still needs a check by QA or the integrity
    auditor, because Main is not independent of the code.
- (h) decided by the user, 2026-12-11 (below).
- The user approved the gate (d) cost pilot (1 run) and the gate (f)
  tuning grid (48 runs) on 2026-12-11, the grid to start after the pilot
  unless the pilot shows it is infeasible.
- Open: v3 gates (d) cost pilot and (f) regime tuning (runs); QA's
  check of the two scripts and the (e) review; each run needs the user's
  go-ahead.

**Accounting review, v3 gate (e) (2026-12-10) [derived, Main; to be
checked by QA or the integrity auditor].** Scope: `smpc_dp`, the only
mechanism N1 uses (`privacy.py`, `server_app.py`, `training.py`).
- Conversion. `rho_from_eps` inverts ε = ρ + 2√(ρ·ln(1/δ)), the zCDP to
  (ε, δ) bound of Bun & Steinke 2016, Prop. 1.3 [lit, verify]: with
  x = √ρ, x² + 2x√L − ε = 0 gives x = √(L + ε) − √L. Correct.
- Composition. ρ per round = ρ_total / T, by adaptive zCDP composition
  over the T = 32 noisy releases. One release per round; checkpoint
  selection and the final model are post-processing.
- Per-round mechanism. Each client clips its joint delta to C, then adds
  N(0, base / h_min) per coordinate, with base = (2C)² / (2ρ) and
  h_min = N − Cmax − Smax (clip before noise, `protect_client_update`).
  With at most Cmax colluders (whose noise the adversary subtracts) and at
  most Smax stragglers (whose noise is missing), at least h_min honest
  shares stay in the sum, so its noise variance is at least base. The
  Gaussian mechanism then gives ρ = Δ² / (2·base) per round for
  sensitivity Δ = 2C. Correct.
- Sensitivity 2C. Replace-one adjacency on the clipped sum (one client's
  update swapped for another, each of norm ≤ C). Under add/remove
  adjacency it would be C, so 2C is conservative. The split clip keeps the
  joint bound (squared group bounds sum to C²). The server divides by m,
  which is data-independent; the straggler schedule is seeded and
  data-independent.
- δ = 1e-5 is below 1/N at both N.
- `calibrate`'s u, k and its internal check concern LightDP only; for
  `smpc_dp` only `normal_var` = base is used.
- The validation holdout is server-side data, not client data, so
  selection by validation accuracy is post-processing.
- **Boundaries of the statement (not errors in the calibration).**
  - The noise is pseudo-random from `stable_seed(seed + 33, …)`, and the
    seed is in `run_config.json`. A seed-aware party can regenerate and
    subtract it. So ε describes the modelled mechanism, not this
    implementation, consistent with SMPC being idealized.
  - Plaintext telemetry (pre-clip norms, clip flags) is outside the claim.
  - Float32 Gaussian sampling; floating-point attacks are out of scope.
  - Hyperparameters tuned on the same CIFAR-10 data (gate (f)) are not
    accounted for.
- Verdict: the calibration matches its stated model for `smpc_dp` at
  sensitivity 2C. ε values stay labelled as noise levels under that model,
  with the boundaries above.

**Stragglers, v3 gate (h).** A design choice for the user, not a
derivation. With `simulate-stragglers` on (the default, used by every
earlier run), each round drops 0 or 1 client (seeded). Under `smpc_dp`
the noise is calibrated to the worst case either way, and σ² per
coordinate differs by under 0.4% between m = N and m = N − 1 (gate (b)
table). The choice matters for LightDP, which N1 does not use.
**Decided by the user, 2026-12-11: simulate stragglers** (the default),
for every N1 run including gate (d) and gate (f). The accountant column is
therefore both m = N and m = N − 1, as in the gate (b) tables.

**Gate (f) rule (draft, 2026-12-10; the grid needs the user's approval).**
- Arm: FFA r = 8 (α = 16), `smpc_dp` at ε = 4, joint clip, T = 32,
  batch 32, momentum 0.9, `head-lr-multiplier` 1, stragglers per gate (h).
  ε = 4 is the middle of the noise grid, so C is chosen under noise.
- Grid: lr ∈ {0.05, 0.1} × local epochs ∈ {1, 3} × C ∈ {0.5, 1, 2},
  12 configurations. The lr values are the C1 v2 regime grid; the epoch
  values are the two N = 10 probe regimes; C brackets the default.
- Per regime (N = 1000 and N = 300), on 2 tuning seeds: 48 runs.
- Tuning seeds 3101 and 3102, adapter seeds 4101 and 4102. Predictor and
  evaluation seeds must avoid them.
- Exclusion (QA, 2026-12-11): a configuration is excluded if any of its
  tuning runs diverged (a non-finite `val_loss` in `history.csv`).
  `selected_validation_accuracy` is the best over rounds, so a
  configuration that peaks and then diverges could otherwise win, and its
  predictor runs would end with a non-finite round-T `B`. If every
  configuration of a regime diverges, the regime is blocked.
- Selection, per regime, among the remaining configurations: the highest
  mean `selected_validation_accuracy` over the two tuning seeds. Exact
  ties go to the smaller C, then fewer epochs, then the lower lr. Test
  accuracy is not used. (QA's optional rule, preferring the simpler
  configuration within 0.5 pp of the best, is not adopted.)
- Caveats: tuning is at r = 8 and ε = 4 only, so the rank and ε effects
  are conditional on that choice (the best C may shift with noise).
  Two seeds × 12 configurations make the winner noisy.
- The chosen (lr, epochs, C_f) per regime and the tuning table go to QA
  before any predictor run. The gate (b) table is then taken at C_f.
- These are tuning records, not results.
- Cost: unknown until gate (d). If the one-round pilot shows the grid is
  too slow, it is cut before launch, and the cut is recorded here.

**Implementation choices not fixed above (2026-12-10; for QA's review
before the SHA-256 is recorded).**
- Σ_t σ²_t for a cell is the mean over that cell's two noisy r = 8 runs.
  Each run's sum is recomputed with `calibrate` as the probe does, and
  must match the logged `aggregate_noise_variance` (relative 1e-6).
- Extensions already done in a regime are counted from the ε values
  outside the base grid: max(number below 1, number above 16).
- With ε = 16 cut, the upward step (doubling 8) re-adds the cut cell. It is
  proposed and flagged (`reinstates_cut_eps16`), and the user decides on
  the budget (QA, 2026-12-11).
- If the R check fails and R is measured per rank, the shrink rule is
  applied per rank across all cells (as in Predictor step 2), not per cell.
- Non-finite round-T `B`, telemetry or noise sums stop the predictor
  ("incomplete", naming the run); see "Diverged predictor runs".
- The predictor rejects the gate-(f) tuning seeds and records each
  regime's clip, lr, local epochs, seeds and adapter seeds. The analysis
  checks every evaluation run against them (`smpc_dp`, joint clip,
  α = 2r for FFA, the regime's C_f, lr and epochs) and requires evaluation
  seeds and adapter seeds disjoint from the predictor and tuning seeds.
- A failed evaluation cell drops its pair only if it is an FFA or
  `head_only` cell (or its method cannot be read). Failed descriptive
  standard-LoRA cells do not.
- The accountant table reports the per-column noise energy 512·32·σ² and,
  separately, the debiased rule's threshold with its 1 + 2√(2/512) ≈ 1.125
  margin (563 and 634 at N = 300, ε = 1, C = 1).
- A failed R check with the per-rank noisy arms missing stops the script
  (exit 3) and writes the R-check result, so the user decides before the
  48–60 runs.
- The predictor rejects runs whose `lora_alpha` is not 2r, and split runs
  whose f is not 0.99, and it requires the split arm's (seed,
  adapter-seed) pairs to match the C_f arm's.
- Power SD: the noisy pool takes every main noisy cell with both seeds
  (r = 8 cells and the r = 1 R-check cell; extension or per-rank cells if
  run).
- Analysis: evaluation pairs are identified by seed (one adapter seed
  per seed is enforced). Ties in the best constant and the per-cell best
  rank go to the lowest rank. The bootstrap and permutations use the
  fixed generator seed 20261210. The permutation p is (k + 1)/(B + 1),
  two-sided on |ρ|. The analysis refuses a predictor JSON whose status is
  not `testable`, and returns `untestable_in_range` unchanged.
- The user approves the predictor stage. Separately, after the predictor
  JSON is committed, the user approves the evaluation stage.

## Results and deviations

- **Gate (d) cost pilot, 2026-12-11 (smoke test, not a result).** Sweep
  `results/sweeps/20261211T_n1_cost_pilot_v1` (`configs/sweeps/n1_cost_pilot.toml`):
  one round at N = 1000, FFA r = 8, `smpc_dp` ε = 4, 3 local epochs, seed
  3901 / adapter seed 4901, CPU (AMD Ryzen AI 9 465, 10 cores), 4 Ray CPUs
  [measured].
  - Wall time 8 min 37 s for the sweep, of which the client round took
    about 6.7 min at a steady 2.5 clients per second; 999 of 1,000 clients
    were active (one simulated straggler); 44,955 records, 45 per client.
  - Local training is 0.32 s per client (mean); the rest is per-client
    setup. Flower's simulation rebuilds each client every round, but the
    layer3 features are cached per (N, seed), so round 1 includes feature
    computation that later rounds and later tuning settings skip.
  - So 6.7 min per round is an upper bound for later rounds. Worst-case
    projection: about 3.6 h per 32-round run at N = 1000, about 5 days for
    the 48-run grid on this CPU [estimated]. The steady per-round cost is
    read from the first tuning run's rounds 2 onward.
  - The grid was started on 2026-12-11 under the user's approval (the
    pilot did not show it infeasible).
  - Steady cost from the first tuning run (N = 1000, 1 epoch): round 2
    took about 4.0 min with features cached [measured]. Projection: about
    3–3.7 days for the 48-run grid on this CPU [estimated]; the predictor
    stage adds several days and the evaluation stage about 2–3 weeks, so
    gate (d) points to the lab RTX 3090 for evaluation. The user chose to
    keep the grid running on this laptop (2026-12-11).

- **Gate (d) lab cost pilot, 2026-12-12 (smoke test, not a result).** Sweep
  `results/sweeps/20261212T_n1_cost_pilot_lab_v1` (`configs/sweeps/n1_cost_pilot.toml`):
  one round at N = 1000, FFA r = 8, `smpc_dp` ε = 4, 3 local epochs,
  seed 3901 / adapter seed 4901. Hardware: NVIDIA GeForce RTX 3090
  (24 GiB, driver 580.196.07), 12th Gen Intel Core i9-12900K (24 logical
  CPUs reported by `lscpu`). Flags: `--device cuda --gpu --gpu-fraction 0.1
  --num-cpus 1`; `OMP_NUM_THREADS=1`, `PYTHONUNBUFFERED=1` [measured].
  - `training.log` records `selected_device=cuda`. All 1,000 clients
    completed; 999 were active (one simulated straggler), with 44,955
    records [measured].
  - The first-to-last `[clients] round 1/1` progress timestamps span
    357.31 s (5 min 57 s); Flower reports 368.05 s for the round and
    the sweep finished in 397 s [measured].
  - Compared with the laptop pilot, this is 44.69 s faster than its
    6.7 min first round with feature computation, but 117.31 s slower
    than its roughly 4.0 min cached rounds [derived]. The lab run is
    therefore not clearly faster; do not start the gate (f) grid.
  - Ray reported that its metrics exporter agent could not initialize;
    metrics were not exported, but the simulation completed without
    client failures [measured]. The first invocation failed before fit
    because the interrupted venv install left `rpds-py` incomplete;
    that package was reinstalled and the same sweep command resumed to
    completion. No `src/` files were changed.
