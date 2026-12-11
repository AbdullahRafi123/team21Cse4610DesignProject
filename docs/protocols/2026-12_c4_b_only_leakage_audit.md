# Experiment protocol: C4 — reconstruction from federated B-only updates

**Status:** Draft (2026-12-09). Integrity audit: APPROVE, 2026-12-09
(second round). After that, it was revised for the Novelty review: the
framing, the per-part attack loss, the rank factor, the related work and
the `A`-secrecy scope. Re-audit: APPROVE, 2026-12-10, with its three notes
applied (the SMPC/LightDP scope, the telemetry source, and one 16-round
start run per FFA rank). Revised 2026-12-11 for QA's design check (the
8r projection wording, threat-model details, the clipping scope, the
LoRA mechanism) and the key secondary (span enrichment), agreed by QA and
Novelty. **Needs re-audit.** Not approved to run, not launched.
**Owner:** team 21 (drafted by the Main session at the user's request)
**Created:** 2026-12-09
**Code revision:** 15c0d34 (drafting base; the attack code does not exist yet)
**Protocol revision:** this file, draft revised 2026-12-10

**Scope.** This is an audit of this repository's own system. It uses our
own model, our own training pipeline, CIFAR-10, and the updates that our
own simulated clients produce. It does not target any third-party system,
model or dataset. The user approved drafting on 2026-12-09. Runs, and the
attack code itself, need the user's approval before they are written or
launched.

## Question and hypothesis

- **Research question.** Consider an honest-but-curious server that sees
  one client's plaintext round update. How much of that client's training
  data can it reconstruct when the upload is:
  - the head only;
  - the head + `B` (FFA-LoRA, frozen `A`): the upload layout this
    repository uses for FFA-LoRA. Under `smpc_dp` and `lightdp` the server
    never sees one client's update (SMPC is idealized and LightDP's masks
    are simulated here; in this simulation a seed-aware server could also
    regenerate the LightDP masks). So a `no_dp` result measures what
    secure aggregation and DP protect against. It is not a vulnerability
    of the deployed private configuration. The protection in `smpc_dp`
    and `lightdp` comes from aggregation and noise, not from clipping:
    the per-part cosine loss is invariant to rescaling each part, and both
    the joint clip and the `head_adapter` split clip only rescale parts.
    So a `no_dp` result applies equally to a clipped, un-noised update
    [derived, QA, 2026-12-10];
  - the head + `A` + `B` (standard LoRA)?
- **Why.**
  - Hu, Düngler, Schölkopf & Sanyal (arXiv 2601.21719, 29 Jan 2026) show
    that noise-free LoRA-FA (frozen `A`, B-only updates) is not DP. They do
    this with a membership-inference attack in a centralized setting
    [lit, Novelty ledger §3g item 7].
  - That read covered the body verbatim, and the tail (Appendix E–F) only
    as a summary. As read, the paper has no reconstruction attack and no
    federated setting.
  - Reconstruction from adapter updates exists for:
    - ViT LoRA ("Breaking the Privacy Promise", arXiv 2611.09652);
    - generic LoRA (MineGrad, arXiv 2608.01521);
    - text models (arXiv 2601.17533);
    - a malicious server with a poisoned pretrained model (PEFTLeak,
      CVPR 2025).

    [lit, Novelty ledger; each must be re-read before citing.] None was
    found that targets FFA-style B-only conv-adapter updates from multi-step
    local training under an honest-but-curious server.
- **Primary hypothesis (H-C4).** From an FFA-LoRA client update (head +
  `B`), the layer3 activations of the client's records can be
  reconstructed better than from the head part of the same update alone.
  This is tested in the v3 regime (about 45 records, the v3 local epochs).
  The hypothesis is one-sided.
  - The head + `B` view contains the head-part view. So an optimal
    attacker cannot do worse with it. A practical optimizer can, because
    the larger objective is harder and `B` can dominate the cosine. The
    attack therefore makes the contrast monotone by construction (Stage 1
    below).
  - Reason to expect a gain [inferred]: the head sees only pooled
    512-dimensional layer4 features.
  - For an adapted conv with input x, the gradient is
    dL/dB = s·Σ_p G(p)·(A∗x)(p)ᵀ, summed over spatial positions p. Here G
    is the gradient at the conv's output and A∗x is the frozen `A`
    applied to the input.
  - Two adapted convs, `layer4.0.conv1` and `layer4.0.downsample.0`, take
    the layer3 activation directly as x. So their `B` updates are a fixed
    random projection of the very quantity being reconstructed.
  - **Expectation, stated now (Novelty and QA, 2026-12-09; made precise
    by QA, 2026-12-10).** The direct route exposes a known, seeded
    low-dimensional projection of each record's layer3 activation: at most
    8r values per record, weighted by the output gradient and summed over
    the batch and positions [derived, QA]. It is not a linear sketch: dL/dB
    is bilinear, linear in A∗x only given G, and G depends on x and the
    label.
    - Count at 64 px (layer3 is 256 × 4 × 4). `layer4.0.conv1` (3 × 3,
      stride 2, pad 1) gives r values at each of 4 output positions.
      `downsample.0` (1 × 1, stride 2) samples only 4 of the 16 input
      positions, r values each. So at most 8r direct projections: 8 at
      r = 1, 64 at r = 8, 256 at r = 32. Everything else leaks through
      nonlinear routes (later layer4 convs, the head).
    - Expectation for the descriptive rank axis: direct-route information
      grows with 8r.
    - Subspace statement for FFA (not a prediction of total leakage
      against steps): `A` is frozen, so the direct-route ΔB stays inside
      `A`'s fixed row space (at most 8r dimensions) at any step count.
    - LoRA, first order (QA, corrected 2026-12-11): ΔA = Σ (B_tᵀG)·patch(x)ᵀ.
      Once `B` ≠ 0 (round 16), it exposes weighted full 2,304-dimensional
      input patches from the first step, not projections. This is the
      mechanism for the LoRA-vs-FFA contrast at a fixed step count.
    - Neither method has a derived sign for leakage against local steps:
      the upload is one summed delta per round, and longer unrolls with
      unknown shuffles make the attack harder. So no step trend is
      predicted for either method.
    - For an optimal attacker, the primary contrast is close to certain by
      information monotonicity, so its outcome carries little
      information.
    - The primary test stays, as a sanity check with its expectation
      stated.
    - The headline results are descriptive: how much leaks, and how
      leakage scales with record count, local steps and rank.
- **Primary outcome and unit.**
  - For each client: the mean, over its records, of the **centred** cosine
    similarity between each true layer3 activation (256 × 4 × 4 at 64 px)
    and its best-matched reconstruction.
  - Two views per record. Local training draws a random horizontal flip
    per record per step and uses one of two cached layer3 views
    (`training.py`). So each record has two true activations, unflipped
    and flipped.
    - A reconstruction's score against a record is the larger of its
      centred cosines with the two views.
    - The same rule is used for every arm, the negative control and the
      baselines.
  - Centred means that the public dataset-mean activation is subtracted
    from both vectors before the cosine. That mean is taken over the
    CIFAR-10 test split, which is public. In this audit the test split is
    used only for this mean.
  - Why centred: the activations follow a ReLU and are non-negative, so a
    raw cosine has a high floor. An attacker that outputs the mean
    activation for every record could already score well.
  - Matching is one-to-one, by the Hungarian algorithm on centred cosine
    distance.
- **Secondary outcomes.**
  - Pixel level: PSNR and SSIM after inverting the frozen
    conv1–layer3 prefix (stage 2 below). LPIPS only if its weights' license
    is confirmed.
  - Label recovery accuracy.
  - Raw (uncentred) cosine, shown next to the mean-activation baseline.
  - The known-labels variant and the true-shuffle-order variant, both as
    upper bounds.
  - The same contrasts for standard LoRA against FFA-LoRA.
  - **Key secondary: span enrichment of `B`'s added leakage** (agreed by
    QA and Novelty, 2026-12-11). The single pre-declared key secondary,
    one-sided 95%, outside Holm. Defined in Analysis plan, step 2.
- **Confirmatory or exploratory.** Confirmatory for H-C4 once approved. The
  pixel level and the DP arm are exploratory.

## Threat model

- **The server is honest-but-curious.** It runs the protocol unchanged.
  It does not alter the model or the pretrained weights, so PEFTLeak-style
  poisoning is out of scope.
- **The server knows:**
  - the architecture and the frozen weights;
  - `A`, which is regenerated from the public `adapter-seed`;
  - the round-start global model;
  - the client's lr, local epochs, batch size and momentum, and
    `head-lr-multiplier` (the head has its own lr, `training.py`);
  - that the local optimizer state (SGD momentum) is reset every round;
  - the client's record count, which `train_rounds.csv` reveals anyway.
- **It does not know** the client's data, its labels, or its local
  randomness (shuffle order, flips, and any client-side noise).
  - A known-labels variant is reported as an upper bound.
- **The simulation versus the model.** This simulation derives every
  client's randomness from values in the run config, which the server
  holds:
  - the shuffle and flip generator is seeded with
    `seed + partition_id·1,000,003 + round·9,176` (`training.py`);
  - the noise seeds are `stable_seed(...)` of the run seed, the round and
    the client (`privacy.py`).

  A real deployment would keep these private on the client, and the
  audit models them as private.
  - The oracle variant, which knows the true order and flips, is therefore
    what a seed-aware server could do against *this implementation*.
  - Against a seed-aware server, `vanilla_dp` noise could be regenerated
    and removed, so the arm would collapse to `no_dp`. The `vanilla_dp`
    arm models a private noise seed.
  - This is a limit of the simulation, in line with the existing scope
    statements (LightDP masks are simulated; SMPC is idealized).
- **Where plaintext individual updates exist in this repository.**
  - `no_dp`: the server receives each client's update in plaintext. This is
    the primary setting.
  - `vanilla_dp`: each client adds its own noise, and the server receives
    the noised update. This is a secondary, exploratory arm at matched
    per-client noise. At v3's N = 1000, ε = 8, the per-round noise norm is
    about 40 against a clip of 1 [derived, C1 v3]. So this arm is expected
    only to confirm the chance level.
  - `smpc_dp` and `lightdp`: the server sees only the aggregate. SMPC is
    idealized and LightDP's pairwise masks are simulated. This audit says
    nothing about attacks on aggregates.
- **Telemetry.** Even under `smpc_dp` and `lightdp`, each client sends
  plaintext pre-clip norms and clip flags. This is the one per-client
  plaintext channel in the deployed private configuration. The main attack
  does not use it. Auditing it is named follow-up, not tested here.

## Methods

- **Model and data.** As in C1 v3: CIFAR-10 at 64 px, a frozen ImageNet
  ResNet-18 up to layer3 (with cached activations), LoRA on the five layer4
  convs, a linear head, and frozen BatchNorm.
  - FFA r = 8 is the primary arm.
  - α/r is held at 2 for every rank (see N1, "Arms per cell").
  - lr, local epochs and batch size 32 come from C1 v3 gate (f) at about
    45 records per client.
- **Updates attacked.** Each client trains locally with the pipeline's own
  `training.py` code path from a fixed round-start model.
  - The attack harness reuses that code to produce the update; it does not
    re-implement training.
  - The harness also logs the true records, for scoring only.
- **Stage 1: feature-level attack** (the primary outcome).
  - The attack optimizes dummy layer3 activations, which are non-negative
    because they follow a ReLU, plus soft labels.
  - The objective is that simulating the client's local training from the
    round-start model reproduces the observed update.
  - The loss is cosine distance on the upload, in the style of Geiping et
    al. 2020, "Inverting Gradients" [lit, verify].
  - **Per-part normalization (fixed now).** The loss is the sum of one
    cosine distance per uploaded part: head, `B`, and `A` for LoRA. Each
    part is normalized on its own.
    - Reason [measured, N = 10, clip-only arms, seed 2070, median over
      rounds]: at 45 records `B` carries
      only about 3.5–10% of the pre-clip update energy (N1, "Testability
      risk"). One cosine over the concatenated upload would let the head
      dominate, and `B`'s information would be under-used.
    - The head-part-only attack uses just the head term.
  - It is unrolled over the client's local steps, in the style of Dimitrov
    et al. 2022, "Data Leakage in Federated Averaging" [lit, verify].
  - The number of dummy records equals the known record count.
  - **Unknown batch membership (fixed now, before the cost pilot).** At 45
    records and batch size 32, each epoch has two batches (32 + 13). The
    shuffle order is unknown to the attacker.
    - Within one epoch, the dummy records are free variables, so assigning
      dummy slots to the 32 + 13 batches in a fixed order loses nothing.
    - Later epochs reshuffle. Each restart draws its own permutation per
      later epoch, independent of the client's seed, and simulates with
      it. The best restart is still chosen by attack loss. This is the
      primary attack, and it uses the existing restart budget.
    - **Flips.** Each dummy record has one activation x̃. Its flipped view
      is modelled as the horizontal flip of x̃'s 4 × 4 spatial grid.
      - This is an approximation [inferred]: the cached flipped view is
        the activation of the flipped image, which a spatial flip only
        approximates.
      - Each restart draws its own flip mask per step, as it does for the
        permutations.
    - Oracle variant: the true shuffle order and the true flips. It is
      reported as an upper bound on what knowing them is worth. It is also
      what a seed-aware server could do against this simulation (Threat
      model).
    - "One local step" uses one batch. It is scored against the records in
      that batch only.
  - **Monotone contrast by construction.** The head + `B` attack's
    restarts include one initialized from the head-part attack's solution
    for the same client update. The best restart is still chosen by the
    head + `B` attack loss. So head + `B` can lose to head-part only
    through that loss choice, not through a bad start.
  - Optimizer, iterations and restarts are fixed by the cost pilot and the
    positive control. They are the same for every arm.
- **Stage 2: pixel-level attack** (exploratory).
  - Reconstructed layer3 activations are inverted to pixels through the
    frozen prefix, by optimization with a total-variation prior.
  - Control: the same inversion from the *true* activations. This bounds
    how much the frozen prefix reveals by itself. The pixel result is read
    only relative to it.
- **Positive control** (validates the attack code).
  - Setting: a head-only upload, one record, one local step.
  - The pooled 512-dimensional layer4 feature is then recoverable
    analytically from the head's weight and bias update. This is a known
    result for a linear layer with a bias [lit, verify citation].
  - Pass criterion: the optimization attack's reconstruction, passed
    through the frozen layer4 and pooling, reaches cosine ≥ 0.99 with the
    true pooled feature.
  - This checks the attack code only. It says nothing about recovering the
    4,096-dimensional layer3 activation.
- **Negative control** (sets the chance level). The attack runs on an
  update from a *different* client and is scored against this client's
  records.
- **Mean-activation baseline.** A trivial attacker outputs the public mean
  activation for every record. Its centred vector is zero, so its centred
  cosine is undefined (0/0) and is set to 0 by convention.
  Its raw cosine is reported next to the raw-cosine results, to show the
  floor that centring removes.

## Planned runs

| Factor | Levels |
| --- | --- |
| Attacker's view | FFA client update, head part only; FFA client update, head + `B` (primary pair); LoRA r = 8 update, head + `A` + `B`; `head_only`-method update (secondary) |
| Records per client | 1, 8, 45 |
| FFA rank (descriptive) | r ∈ {1, 8}; 32 if the cost pilot allows (α = 2r, so α = 64 at r = 32). Primary contrast at r = 8 only. |
| Local training | one step; the v3 local epochs (gate (f) of C1 v3) |
| Round | 1 (`B` = 0) and 16 |
| Privacy | `no_dp` (primary); `vanilla_dp` at the per-client noise of v3's N = 1000, ε = 8 (exploratory) |

- **The primary pair is one update, seen two ways.** The FFA client trains
  head + `B` as deployed. The two attacks differ only in what they observe:
  - the head part alone;
  - the head + `B`.

  Both attacks simulate the full head + `B` local training. So the
  contrast measures the information in `B`, from the same update and the
  same start model.
- **Start models.** The round-1 start is the shared pretrained
  initialization with `B` = 0 and the seeded head.
  - The round-16 start for an upload type is the round-16 server
    checkpoint (`fedavg_server_checkpoint.pt`, `round` asserted to be 16)
    of a `no_dp` run of that same adapter method. These are 16-round runs
    on one fixed seed and adapter-seed.
  - Each FFA rank has its own round-16 start: one 16-round `no_dp` run
    per FFA rank run (r = 1 and 8, and 32 if run), on the same seed and
    adapter-seed.
  - So the training runs needed before any attack are all 16-round
    `no_dp` runs: one per FFA rank (2, or 3 with r = 32), one LoRA r = 8
    and one `head_only`. That is 4 runs, or 5 with r = 32. Each needs the
    user's approval like any other run.
  - The primary pair shares the FFA r = 8 run's checkpoint.
  - The LoRA and `head_only`-method rows use their own runs' checkpoints.
    So they are paired with FFA on client data, but not on start model.
- **Targets.** 20 clients per cell, drawn by a fixed seed from the
  partition of the FFA run. That run uses v3's N = 1000, so a client has
  about 45 records.
  - The 1- and 8-record levels take the first 1 or 8 records of a seeded
    permutation of each target client's records.
  - **Pilot clients are disjoint from target clients.** The cost pilot may
    choose iterations and restarts only by attack loss, run time and the
    positive control. True-record similarity on pilot clients is used
    for one thing only: the SD in the precision rule below, which sets the
    client count. It never sets attack settings.
- **Precision (fixed now).** The cost pilot estimates the SD of the paired
  centred-cosine difference. If the 95% half-width at 20 clients would
  exceed 0.05, the client count is raised to reach it, up to 50. That
  count is fixed before the attack sweep.
  - The cost pilot also estimates the client SD of the key secondary's
    contrast (Analysis plan, step 2), on pilot clients only. It is
    reported; it does not change the client count.
- **Attack seeds.** Restarts are part of the attack. For each client, the
  best restart by attack loss (never by true similarity) is scored.
- **Note on round 1.** At round 1, `B` = 0, so LoRA's `A` gradient is zero
  at the first local step. LoRA and FFA then differ only from step 2 on.
  The round-16 level exists for this reason.
- **Compute.** Each attack iteration unrolls local training through layer4
  and the head; stage 2 runs through the frozen prefix. A cost pilot (one
  cell, a few clients) decides between the CPU and the lab RTX 3090 and
  sets the iteration budget. It is labelled a smoke test.
- **Failures.** A crashed attack is rerun and listed. A converged attack
  with a poor score is a result, not a failure.

## Analysis plan

Script: `scripts/c4_leakage_analysis.py` (to be written; its SHA-256 is
recorded before the attack sweep).

1. **Primary test.** At 45 records and the v3 local epochs, round 16,
   `no_dp`: the paired difference in per-client mean best-match centred
   cosine, between the attack that sees head + `B` and the attack that
   sees the head part only, on the same FFA client updates.
   - The interval is a one-sided 95% bootstrap lower bound (10,000
     resamples of clients).
   - **Supported**, which is called "`B` adds leakage", needs both of:
     - the lower bound is above 0;
     - at least 10% of the head + `B` attack's records, pooled over
       clients, exceed
       the negative control's 99th-percentile centred cosine in the same
       cell. By construction about 1% of chance-level records would.
   - **Not supported** otherwise, reported as a null result. A positive
     difference that misses the 10% bar is reported as "detectable but
     below the pre-registered leakage bar".
   - The two-sided 90% interval is reported as well. A negative estimate
     points to a weakness in the attack, not to less leakage, because the
     head + `B` view contains the head-part view.
2. **Key secondary: span enrichment (fixed now; QA and Novelty,
   2026-12-11; no new runs).** One-sided 95%, outside Holm.
   - **Exposed subspace.** P_A is the orthogonal projector onto the row
     space, in the 4,096-dimensional layer3 space (256 × 4 × 4), of FFA's
     direct-route maps: `layer4.0.conv1`'s `A` applied to patches at its
     4 output positions, and `downsample.0`'s `A` at its 4 sampled
     positions (rows and columns 0 and 2). d_A is the computed numerical
     rank of the stacked rows (at most 8r). `A` is public, so P_A is
     public. Every vector is centred by the public mean.
   - **Placebos.** K = 20 matrices A′ from the same initialization
     distribution (unused seeds of the same family), each P_A′ built
     exactly like P_A.
   - **Per record.** For each Hungarian-matched record, in the matched
     view's coordinates, with x̂_h (head-part attack) and x̂_hB (head +
     `B` attack):
     - Δ_S = ‖S(x̂_h − x)‖² − ‖S(x̂_hB − x)‖², for S ∈ {P, I − P};
     - Enrichment(P) = Δ_P / ‖P x‖² − Δ_{I−P} / ‖(I − P) x‖².
   - **Test.** Per client, the mean of Enrichment(P_A) minus
     mean_k Enrichment(P_A′_k). One-sided 95% client-bootstrap lower bound
     (10,000 resamples). Cell: FFA r = 8, round 16, 45 records, the v3
     local epochs, `no_dp`, non-oracle (the primary cell).
   - **Effect size, with a 90% interval.** Concentration ratio =
     [Σ Δ_{P_A} / Σ (Δ_{P_A} + Δ_{I−P_A})] / (d_A / 4,096), a ratio of sums
     within each client, with a client bootstrap. Also reported divided by
     the placebo mean ratio. The claim "`B`'s added leakage is k×
     concentrated in a known d_A/4,096 subspace" is reported only if the
     primary test's lower bound (step 1, head + `B` against head part) is
     above 0; otherwise "not estimable". The ratio's denominator is `B`'s
     total added gain, so it is estimable whenever that gain is positive,
     whatever the enrichment test's result; if the enrichment test fails,
     the ratio is still reported and is expected near the placebo ratio
     (QA, 2026-12-11).
   - **Flips.** Each view is projected in its own coordinates; the test
     uses P_A on the matched view. A record can be seen in both views
     across steps, and the flipped view is approximately the spatial flip
     F of x. F maps the downsample's columns {0, 2} to {3, 1}, so with
     flips all 16 positions are touched. Sensitivity: the union
     span{P_A, P_A·F} (at most 16r dimensions), with placebos built the
     same way.
   - **Descriptive companions.** Rank r = 1 and 8 (and 32); the
     complement-only term (no placebos); LoRA r = 8 using A_0's span
     (expected lower but not zero, because `B` still exposes A_t∗x ≈ A_0∗x
     while ΔA exposes full patches); the oracle variant.
3. **Secondary contrasts (Holm-adjusted, reported as descriptive).**
   - Head + `B` vs head part at the other record counts, step counts and
     rounds.
   - LoRA vs FFA, and FFA vs the `head_only` method, in every cell.
     LoRA vs FFA tests the hypothesis that `A` is the more exposed matrix
     (SHE-LoRA, arXiv 2505.21051 [lit, re-read before citing]).
   - Leakage against FFA rank (descriptive). If leakage grows with r, rank
     is both the DP-utility knob (N1) and the leakage knob.
   - The `vanilla_dp` arm against `no_dp`.
   - The step × method interaction, descriptive only. Neither method has
     a derived sign against steps (see the expectation above).
4. **Chance level.** Every similarity is shown next to the negative control
   in the same cell.
5. **Planned figures.**
   - Cosine against record count per upload type.
   - Example reconstructions next to the true-activation inversion bound.
     Images are shown only from CIFAR-10, and the source is stated.

## Not claimed

- No claim about secure aggregation, the SMPC baseline or LightDP. They are
  not attacked.
- No "secret `A`" arm. In this system the server must know `A`: it
  evaluates the global model (`evaluate_global` in `server_app.py`) for
  validation-based checkpoint selection. A secret `A` would need a
  different design, with client-side evaluation, so it is out of scope for
  an audit of this system.
- A third search by the Novelty session (2026-12-09, ledger §3h) still
  found no reconstruction from frozen-`A`, B-only federated updates. That
  is search-level only.
- No claim that FFA-LoRA is private or non-private in general. The result
  holds only for the documented attack, inputs and threat model
  (RESEARCH_STANDARDS §4).
- "B-only updates leak membership" is already shown by 2601.21719 and is
  not ours to claim. Our claim would be limited to reconstruction from
  federated B-only conv-adapter updates.
- No novelty claim until a fresh literature search, with full reads of
  2601.21719 (including its tail), 2611.09652, 2608.01521, 2601.17533 and
  PEFTLeak (Novelty ledger §4).

## Gates before approval

- (a) Attack harness in `src/` or `scripts/`, with focused tests. The
  analytic positive control passes. The span-enrichment code passes two
  harness tests: when the reconstruction differs from x only within P_A,
  the concentration ratio is 4,096/d_A; with isotropic error, the
  enrichment is about the placebo enrichment.
- (b) Negative control implemented. Its chance level is recorded.
- (c) Cost pilot (smoke test) on pilot clients only. It sets the
  iteration budget and hardware.
- (c2) C1 v3 gate (f) is passed: lr, local epochs, and batch size 32 at
  about 45 records per client.
- (d) The literature re-search above, before any novelty wording.
- (e) Release decision. Whether the attack code is published with the
  repository is decided by the team before any release.
- (f) QA checks the design. The integrity auditor reviews this protocol
  (APPROVE/BLOCK). The user approves the runs.

## Results and deviations

None yet.
