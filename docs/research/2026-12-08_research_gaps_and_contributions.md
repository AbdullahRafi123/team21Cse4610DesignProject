# Research gaps and contribution portfolio for Dynamic FFA-LoRA

*Status: proposal, 2026-12-08. Nothing in this document is a measured result.
It contains no accuracy or byte figures from experiments. Every claim carries
one of these labels:*

| Label | Meaning |
| --- | --- |
| **[lit]** | Stated by the cited paper (read via abstract or search summary; check the full text before citing in the thesis). |
| **[code]** | True of this repository at commit `969f2b7`, verifiable by reading the named file. |
| **[derived]** | Follows from a short derivation given here; not yet checked empirically. |
| **[hyp]** | A hypothesis to be tested. |
| **[est]** | An order-of-magnitude estimate that must be replaced by a pilot measurement. |

Many of the cited papers are 2025–2026 arXiv preprints. Arxiv identifiers are
given as returned by search. Before any of them enter
[REFERENCES.md](../REFERENCES.md), confirm the authors, title, venue and
version.

A follow-up screen of low-hanging candidates, with controls the C1–C4
claims need, is in [the second-wave gap screen](2026-12-08_second_wave_gaps.md).

---

## 1. Where the project stands

The current contribution, **Dynamic FFA-LoRA**, consists of the following:

- **Frozen, seeded A.** Each convolution in ResNet-18 `layer4` has a frozen LoRA
  A factor generated from a seed. Only B and the classifier head are trained
  and uploaded [code: `adapters/lora.py`, `adapters/codec.py`].
- **Exact aggregation.** A is identical across clients and never sent, so
  averaging B is exact in the sense ΔW = (α/r)·mean(B)·A [code; lit: FFA-LoRA].
- **Rank controller.** Rank components are inactive, trainable or frozen.
  - A component freezes when its relative drift is small.
  - A layer grows by `rank-step` when every allocated component is needed to
    reach `rank-energy-threshold` of the squared importance ‖b_i‖·‖a_i‖
    [code: `adapters/rank.py`].
  - Both changes preserve the function: a new component starts with b = 0.
- **Communication ledger.** Upload and download byte counts are derived from
  the payload and logged every round [code: `strategy.py`].
- **Existing privacy machinery.**
  - zCDP calibration [code: `privacy.py`].
  - Client delta clip plus noise for vanilla DP, the *idealized* SMPC-DP and
    LightDP (*simulated* pairwise masks), now applied in the adapter upload
    layout [code: `training.py::protect_client_update`].
  - A linear pixel-reconstruction probe [code: `pixel_probe.py`].
- **Payload sizes at rank 8.**
  - LoRA uploads 156,682 parameters.
  - FFA-LoRA uploads 25,610 parameters.
  - Dynamic FFA-LoRA at the initial rank 2 uploads 10,250 parameters, which a
    smoke run confirmed. The figure comes from the codec arithmetic and is not
    a research result [code].

**What is missing for a thesis-level claim** [code, by inspection]:

1. **Evidence.** There is one dataset (CIFAR-10), a smoke run, and no
   multi-seed comparison.
2. **Baselines.** The only baselines are LoRA and FFA-LoRA, and both are this
   project's own implementations. RoLoRA, FedSA-LoRA, FlexLoRA, HetLoRA and
   FedARA are absent.
3. **Scope of adaptation.** Rank adapts in only five convolutions (the two `layer4` blocks plus the downsample). That is too
   few layers for layer-wise allocation to show much.
4. **Privacy interaction never examined.** The privacy stack and the rank
   controller exist side by side, but their interaction has not been studied
   (see G1).

---

## 2. Literature map (what is solved, what is left)

| Cluster | Representative work | What it solves | What it leaves open |
| --- | --- | --- | --- |
| Frozen-A federated LoRA | [FFA-LoRA](https://arxiv.org/abs/2403.12313) (ICLR 2024) | Exact aggregation; halves LoRA traffic; more stable under DP [lit] | Fixed rank; a fixed random subspace limits expressiveness (the motivation for the follow-ups below) |
| Breaking the frozen-A limit | RoLoRA (alternating which factor is frozen, NeurIPS 2025); [FedSA-LoRA](https://arxiv.org/abs/2410.01463) (share A, keep B local); LoRA-FAIR (ICCV 2025, server-side correction); FedEx-LoRA (puts the residual into W); [FedRot-LoRA](https://arxiv.org/abs/2602.23638) | Restore subspace learning or exactness | Most of these send A at least some of the time, so the payload is larger than FFA-LoRA's B-only upload; none adapt rank |
| Seeded resampling of A | [SPRA-LoRA](https://arxiv.org/abs/2611.13331) | Resamples and freezes A every round from a shared seed; B-only traffic; rank-aware learning rates [lit] | Resamples **all** components every round, with no selective retention; fixed rank; LLM tasks |
| Merge and restart | [FedMomentum](https://arxiv.org/abs/2603.08014), [FedSmoothLoRA](https://arxiv.org/abs/2605.29460), FLoRA, FRLoRA, ReLoRA (centralized) | Cumulative rank beyond r by merging into W | A full reset discards learned structure and optimizer state [lit: FedMomentum]; FLoRA-style stacking costs communication |
| Heterogeneous rank | HetLoRA (zero-padding), FlexLoRA (SVD), FLoRA (stacking), [FSLoRA](https://arxiv.org/abs/2501.19389), [FedRCA](https://arxiv.org/abs/2611.37101) (nested spectral prefixes), [LoRA-A²](https://arxiv.org/abs/2410.22815), [SeFoRA](https://arxiv.org/html/2608.10144) | Clients with different ranks | Secure aggregation is argued only for the shared-rank case (FSLoRA appendix) [lit]; the interplay of masks and DP noise with heterogeneous ranks is not addressed |
| Dynamic or adaptive rank | [Fed-DLoRA](https://arxiv.org/abs/2604.24103), [FedARA](https://arxiv.org/abs/2501.14406), AdaptiveFedLoRA (drift-aware, medRxiv 2026), FLFAR, [spectral rank discovery for ViT](https://arxiv.org/abs/2607.21074) | Rank allocation driven by an SVD, an energy or a bandwidth signal | All allocate from **clean** importance signals. None models how DP noise biases those signals |
| DP plus LoRA | [DP-DyLoRA](https://arxiv.org/abs/2405.06368), [DP-FedLoRA](https://arxiv.org/abs/2509.09097), [FedHSIP](https://arxiv.org/abs/2609.26091), [FedGSA](https://arxiv.org/abs/2608.03267), [FedPower](https://arxiv.org/abs/2605.08443), ["LoRA is DP by sketching"](https://arxiv.org/abs/2409.17538) | Noise placement, factor-noise amplification, rank as implicit privacy | Conflicting findings on rank versus utility under DP; no **adaptive** rank controller that budgets noise energy |
| Inversion attacks on LoRA | ["Breaking the Privacy Promise"](https://arxiv.org/abs/2611.09652) (ViT), [MineGrad](https://arxiv.org/abs/2608.01521) (LLM), PEFTLeak | Shows LoRA updates still leak data [lit] | No evaluation of **B-only (frozen-A)** updates and none on **convolutional** LoRA; no comparison across rank schedules |
| Uplink compression | [FedFit](https://arxiv.org/abs/2610.01537), [SOFT](https://arxiv.org/abs/2505.00333), A/B-specific sparsification (EMNLP 2025) | Quantize or sparsify factors with error feedback | Error feedback interacts with DP noise and with secure aggregation (masks need exact integer or field arithmetic) |
| Convolutional LoRA | [ConvLoRA](https://arxiv.org/abs/2402.04964), [LoRA-Edge](https://arxiv.org/abs/2511.03765), LoRA-C, Fed-DLoRA (ResNet-18) | Adapting LoRA to convolutions | "Federated LoRA has been studied primarily for LLMs and ViTs" [lit, search summary]; a CNN federated LoRA benchmark is thin |
| Secure aggregation for LoRA | FSLoRA appendix; SeFoRA ("linear aggregation enables secure aggregation") [lit] | Shows which aggregation is mask-compatible | No combination of distributed DP and secure aggregation for LoRA was found (search, 2026-12-08) |

---

## 3. Firm gaps

Each gap is stated as something this repository can close. "Firm" means we
can point to the specific cause, either in our code or in the literature, and
to a measurement that would confirm or refute it.

### G1 — Rank controllers are not noise-aware, and DP breaks ours [code + derived]

The controller's two rules both fail in a predictable way under DP noise.

**Grow rule.** `RankController.update` grows a layer when the squared
importance needed to reach `energy_threshold` requires all allocated
components (`rank.py`, lines 164–168).

Under client-level DP, the aggregate that the server receives for a B column
is the true column plus noise. Let n_i be that noise, with per-coordinate
variance σ²_agg over C_out coordinates. Then:

> E‖b̂_i‖² = ‖b_i‖² + C_out·σ²_agg    [derived]

The noise term is the same for every column. It flattens the energy spectrum,
so "all components needed" becomes true by construction. Prediction:
**under DP the controller grows to `lora-rank` regardless of signal**.

**Freeze rule.** The relative drift of a noisy column never drops below the
tolerance, so **components never freeze**. Prediction: Dynamic FFA-LoRA
collapses to FFA-LoRA at the maximum rank, and all of its communication saving
disappears exactly in the privacy setting the project was designed for.

No dynamic-rank method in the cluster above models this bias. FedARA,
AdaptiveFedLoRA and Fed-DLoRA all use clean signals [lit].

### G2 — The trade-off between upload dimension and DP signal-to-noise is unexploited [derived]

Under the client-delta mechanism the client clips the delta to norm C and
adds Gaussian noise with a per-coordinate σ that does not depend on the
dimension P (`protect_client_update`, `add_private_noise`).

The expected squared noise norm is therefore P·σ², while the signal norm is at
most C. The per-round signal-to-noise ratio scales as C²/(P·σ²) [derived].

Moving from LoRA (P = 156,682) to FFA-LoRA (25,610) to dynamic rank 2
(10,250) cuts the noise energy by about 6× and then 15× relative to LoRA, at a
fixed privacy budget [derived from codec counts]. The useful signal is reduced
only if the true update falls outside the retained subspace.

This is the mechanism behind FFA-LoRA's own DP advantage [lit]. **No method
chooses rank to trade subspace truncation error against noise energy.** Prior
results disagree about whether higher rank helps or hurts under DP [lit]. A
principled controller that minimizes "truncation bias + P·σ²" is open.

### G3 — The frozen random subspace limits FFA-LoRA, and every fix costs bytes [lit]

The field moved away from a permanently frozen A because it restricts the
learnable subspace. The fixes all add cost:

- RoLoRA and LoRA-A² sometimes send A.
- FLoRA stacks factors.
- FedSA keeps B local, which gives up a global model.
- SPRA-LoRA resamples **everything** each round and so discards converged
  directions.

**Gap:** a method that recycles **only converged components**, folding them
into W and redrawing their A rows from a seed schedule, at **zero extra
upload or download**. The controller already decides which components have
converged, because the freeze rule is that signal [code]. No paper combines
importance-gated selective recycling with B-only traffic. The closest are
SPRA-LoRA (resample everything) and FedMomentum and FedSmoothLoRA (merge
everything) [lit, search 2026-12-08].

### G4 — Heterogeneous ranks and secure aggregation do not compose [lit + derived]

LightDP and SMPC-DP rely on pairwise masks r_ij that cancel in the sum. That
works only when clients i and j upload the **same coordinates** [code:
`add_private_noise`].

With heterogeneous ranks, as in HetLoRA, FlexLoRA, FedRCA and resource-aware
FL, client i uploads columns 1..r_i. A mask on a coordinate that client j does
not send is never cancelled.

**Gap:** scope the masks per column, on the intersection of the prefixes, and
calibrate noise per column given how many honest clients cover that column.
FFA's linear, exact aggregation of B is what makes this tractable at all:
- Under vanilla LoRA, masking A and B separately still yields the bilinear
  error [lit: SeFoRA].
- FFA-LoRA avoids the error because A is frozen and identical on every client
  [derived].

No federated LoRA paper found treats secure aggregation with heterogeneous
ranks.

### G5 — No leakage evaluation of B-only or convolutional adapter updates [lit]

The inversion attacks above target LoRA on ViTs and LLMs and **show that
leakage persists** [lit]. Two questions remain unmeasured:

- **Frozen-A updates.** Does a frozen, seed-public A plus a low-dimensional B
  upload change how much leaks? A is public, so the attacker knows the
  projection exactly.
- **Rank schedules.** Does dynamic rank 2 → 8 change leakage per round?

The project already has a pixel probe [code], but it attacks a linear model,
not the adapter path.

### G6 — Federated LoRA for CNNs lacks a careful benchmark [lit]

Most federated LoRA results are on LLMs and ViTs. Fed-DLoRA uses ResNet-18
conv LoRA but reports wireless-system metrics [lit]. Conv LoRA has quirks:

- **Shape.** A is r × C_in × k × k and B is C_out × r × 1 × 1.
- **Cost of the A factor.** A is large for 3 × 3 kernels, which is why FFA
  saves about 6× rather than 2× here [code].
- **Frozen BatchNorm.**

This makes a CNN result not a trivial transfer from transformer results.

### G7 — Reporting gap: bytes-to-accuracy and time-to-accuracy under equal budgets [lit, general]

Papers report final accuracy and per-round payload separately. The project
already logs cumulative uplink and downlink [code]. It can therefore report
**bytes-to-target-accuracy** and **rounds-to-target-accuracy** with
confidence intervals across seeds. Most baselines lack this.

### G8 — Internal limitations to fix before claiming anything [code]

- A single dataset.
- Adapters only in `layer4`, with five adapted convolutions, so global layer-wise
  allocation is barely exercised.
- A hand-set energy threshold and drift tolerance, with no sensitivity
  analysis.
- Uniform ±1/√fan_in A only. Orthogonal or SVD-informed A is untested.
- No non-IID sweep at the adapter level.

---

## 4. Divergent solution space

Below are 18 candidates, grouped by the gap they attack. ★ marks a
candidate chosen in §5.

**Privacy × rank (G1, G2)**

1. ★ **Noise-debiased importance.** Subtract the known expected noise energy
   C_out·σ²_agg from each column energy, and replace the drift test with a
   significance test at that noise level.
2. ★ **SNR-optimal rank budget.** Choose the per-round dimension P that
   minimizes estimated truncation error plus P·σ², using the aggregated B
   spectrum. The controller is post-processing of a DP output, so it spends no
   additional privacy budget [derived; see C1].
3. **Rank-dependent clipping.** Set the per-layer clip bound in proportion to
   the active dimension, which redistributes the sensitivity budget.
4. **Public-data warm start.** Pick the rank on a public proxy split, then
   freeze the schedule during private training. This is a cheap baseline
   for item 2.

**Subspace expressiveness (G3)**

5. ★ **Selective rank recycling.** Merge frozen components into W, zero their
   B column, redraw their A row from `seed(round, layer, slot)`, and reuse the
   slot. The cumulative rank grows while the payload stays fixed.
6. **Structured or informed A.** Use orthogonal A, or the top right singular
   vectors of the *public pretrained* conv weight (PiSSA-like, but frozen).
   A remains zero-communication because every client holds W.
7. **Alternating freeze inside FFA.** Train A in rare "subspace rounds" and
   B otherwise, a RoLoRA-lite with a budget on A rounds.
8. **Global subspace from public data.** The server computes activation PCA
   on public data and broadcasts a seed plus a small basis.

**Heterogeneity and systems (G4)**

9. ★ **Nested-prefix FFA-LoRA.** Clients choose a rank prefix from their
   compute or bandwidth budget. Aggregation averages each column only over
   the clients that trained it. This is exact under frozen A and avoids
   HetLoRA's zero-padding shrinkage.
10. ★ **Prefix-scoped secure masking.** Pairwise masks are generated per
    column on the intersection of the two prefixes, and noise is calibrated
    per column by its coverage.
11. **Straggler-tolerant partial uploads.** A slow client uploads its first k
    columns, which reuses item 9. The existing straggler simulator applies
    [code].
12. **Uplink quantization of B with error feedback.** This must be designed so
    error feedback happens *before* DP noise and stays mask-compatible.

**Privacy evaluation (G5)**

13. ★ **Adapter-path inversion audit.** Run optimization-based reconstruction
    of layer3 features and pixels from a single client's B-update. Compare
    LoRA, FFA-LoRA and dynamic rank, with and without LightDP.
14. **Membership inference across rank schedules.** Loss-threshold or LiRA-lite
    attacks on the final global model.

**Personalization and robustness**

15. **Shared and local B columns.** Low-index columns are global and
    high-index columns stay local (FedSA-like, but within the frozen-A
    framework).
16. **Byzantine-robust B aggregation.** A median or trimmed mean per column
    is meaningful because the columns live in a shared, fixed basis.

**Scope and benchmark (G6, G7, G8)**

17. ★ **Conv plus ViT benchmark.** Extend adapters to ResNet-18 `layer3`
    (using a `layer2` feature cache) and add ViT-S/16 or ViT-B/16 with LoRA on
    the attention projections, on CIFAR-100 and one domain-shift set, to test
    whether findings transfer.
18. **Drift-aware schedules.** A re-implementation of the AdaptiveFedLoRA or
    FedARA logic as baselines rather than as a contribution.

---

## 5. Convergence: scoring and portfolio

Each candidate is scored from 1 to 5 on five criteria:

- **N — novelty** against §2.
- **F — feasibility** on one RTX 3090 within the thesis timeline.
- **L — leverage** of code that already exists.
- **E — evidence clarity:** can a clean experiment refute it?
- **R — risk**, where 5 is the lowest risk.

| # | Candidate | N | F | L | E | R | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1+2 | Privacy-aware rank control | 5 | 5 | 5 | 5 | 4 | **24** |
| 5 | Selective rank recycling | 4 | 5 | 5 | 4 | 3 | **21** |
| 9+10 | Heterogeneous, mask-compatible FFA | 4 | 4 | 4 | 4 | 3 | **19** |
| 13 | Adapter inversion audit | 4 | 4 | 3 | 4 | 4 | **19** |
| 17 | Conv plus ViT benchmark | 2 | 4 | 3 | 5 | 5 | 19 (enabler) |
| 6 | Structured or informed A | 3 | 5 | 5 | 4 | 4 | 21 (folded into C2 as an ablation) |
| 12 | Quantized B with error feedback | 3 | 4 | 3 | 4 | 3 | 17 |
| 15 | Shared and local B | 2 | 5 | 4 | 4 | 4 | 19 (FedSA-LoRA already covers this) |
| 7 | Alternating freeze | 2 | 5 | 4 | 4 | 4 | 19 (RoLoRA already covers this) |
| 16 | Robust aggregation | 2 | 4 | 3 | 3 | 4 | 16 |

The scores are the author's judgement, written down so a supervisor can
challenge them.

### Selected portfolio

The thesis narrative is **"Dynamic FFA-LoRA as a privacy-compatible,
communication-adaptive adapter family."**

- **C1** makes the rank controller correct under privacy.
- **C2** removes FFA-LoRA's fixed-subspace limit at no communication cost.
- **C3** makes the method deployable with heterogeneous clients and secure
  aggregation.
- **C4** measures what privacy the method actually buys.
- **C5**, the benchmark, is the evaluation substrate for C1–C4, not a
  separate claim.

---

### C1 — Privacy-aware Dynamic FFA-LoRA (DP-aware rank control)

**Claim.** A rank controller that models DP noise preserves the communication
savings of dynamic rank under client-level DP. At equal (ε, δ) it matches or
beats fixed-rank FFA-LoRA accuracy at lower uplink bytes.

**Hypotheses.**

- **H1.1** [hyp] Under vanilla DP or LightDP, the current controller grows to
  the maximum rank and never freezes, as G1 predicts. This is the motivating
  negative result, and it is cheap and decisive.
- **H1.2** [hyp] The noise-debiased controller keeps the mean active rank at
  most half of `lora-rank` at ε ∈ {2, 4, 8}, with final accuracy within one
  standard deviation (over seeds) of fixed-rank FFA-LoRA.
- **H1.3** [hyp] An SNR-optimal budget beats both fixed small and fixed
  large ranks at small ε, where the noise term P·σ² dominates.

**Method.**

1. **Debiased importance.** The server knows the mechanism variance (from
   `Calibration`) and the number of contributing clients. It uses
   ê_i² = max(‖b̂_i‖² − C_out·σ²_agg, 0)·‖a_i‖².
2. **Noise-calibrated freeze.** Freeze when the drift is below z·√(C_out)·σ_agg
   (a one-sided test) rather than a fixed relative tolerance.
3. **Budget rule.** Pick the active dimension that minimizes the estimated
   truncation energy plus P·σ²_agg. The truncation energy is the debiased
   energy beyond the retained components.
4. **Privacy argument.** Every controller input is either the aggregated,
   already-privatized B or the public seeded A. The controller is therefore
   post-processing and costs no additional privacy budget [derived]. This
   holds in our simulation model; the LightDP and SMPC guarantees themselves
   remain simulated or idealized (AGENTS.md).

**Code changes** (small and contained):

- `adapters/rank.py`: add a `NoiseModel` input to `RankController.update`
  and new `RankSettings` fields (`rank-policy = energy|debiased|snr`,
  `rank-freeze-z`).
- `strategy.py`: pass σ²_agg from the calibration and the active-client count.
- `config.py` and `CONFIGURATION.md`: add the keys.
- Tests: on synthetic B with known noise, the debiased rule must not grow,
  and post-processing must not touch client data.

**Baselines.** FFA-LoRA at fixed r ∈ {2, 4, 8}; the current energy controller;
LoRA under DP (factor-noise amplification [lit]); DP-DyLoRA-style random
truncation (our re-implementation, labelled as such).

**Grid.**

- Methods: {no DP, vanilla DP, LightDP, SMPC-DP (idealized)}.
- ε ∈ {2, 4, 8} at δ = 1e-5.
- Dirichlet α ∈ {0.1, 0.5}.
- 5 seeds.
- CIFAR-10 and CIFAR-100.
- ResNet-18 adapters.

**Metrics.** Final and best validation accuracy; uplink bytes to reach target
accuracy; mean active rank; number of rank changes; privacy accounting
reported from `run_config.json`.

**Status (2026-12-08).** The `debiased` policy is implemented (`rank-policy`). Exploratory pilot P0 (single seed, CPU, 10 clients) supports the direction of H1.1. It also showed a confound: in that regime the adapters' `B` signal is below even tiny noise, so a head-only control is needed before testing H1.2. See [the C1 protocol](../protocols/2026-12_c1_dp_aware_rank.md#pilot-p0--2026-12-08-exploratory-single-seed-cpu-laptop).

**Kill criterion.** If H1.1 is false, meaning the existing controller is
already robust to noise, C1 shrinks to a short robustness result and effort
moves to C2.

---

### C2 — Selective rank recycling: cumulative-rank FFA-LoRA at constant traffic

**Claim.** Recycling converged components gives FFA-LoRA a growing effective
subspace with no added upload or download. This closes most of the accuracy
gap to LoRA and RoLoRA while keeping B-only traffic.

**Method** (function-preserving by construction [derived]). When the
controller freezes component i in layer ℓ at round t:

1. The server and all clients merge it deterministically:
   W_ℓ ← W_ℓ + (α/r)·b_i ⊗ a_i. The server broadcasts only "recycle i at t",
   a few bytes inside the existing `rank_plan` JSON.
2. Set b_i ← 0 and redraw a_i from `stable_seed(seed, "lora-A", name, t, i)`.

The function is unchanged at the moment of recycling because the new
component has b_i = 0. The cumulative rank of ΔW_total can reach r × (number
of recycles).

**Differentiation.**

- **SPRA-LoRA** resamples all of A every round [lit]. C2 keeps the directions
  that are still learning and recycles only the converged ones.
- **FLoRA, FedMomentum and FedSmoothLoRA** merge everything [lit].
- **RoLoRA and LoRA-A²** send A.

Ablations (folding in candidate 6):

- Recycle **none** (current method), **all every round** (SPRA-like), or
  **selective** (C2).
- A initialization: uniform (current), Gaussian, orthogonal-to-merged
  (Gram–Schmidt against recycled rows), or SVD of the pretrained W.

**Hypotheses.**

- **H2.1** [hyp] Selective recycling reaches higher final accuracy than fixed
  FFA-LoRA at equal uplink bytes.
- **H2.2** [hyp] Selective recycling beats "resample all" in rounds-to-target,
  because converged structure is kept.
- **H2.3** [hyp] Orthogonal redraws beat i.i.d. redraws once several recycles
  have occurred.

**Code changes.**

- A `LoRAConv2d.merge_component(i)` method, plus a seed schedule for redraws.
- Merged base weights must be part of the checkpoint so resume stays exact.
  This needs a checkpoint schema bump to v3 with a v2 reader.
- Tests: function preservation, merge determinism across processes, and
  resume equivalence.

**Risk.** Merged noise under DP accumulates in W. That is still
post-processing, but it may harm utility, so pair this experiment with C1.

---

### C3 — Heterogeneous-rank FFA-LoRA with prefix-scoped secure masking

**Claim.** Under frozen, shared A, the following holds:

- Clients may train nested rank prefixes (r_i ≤ r) matched to their budgets.
- Per-column coverage averaging is unbiased, unlike zero-padding.
- Pairwise masks scoped to column-prefix intersections still cancel exactly.

Together these give the first, to our search, federated LoRA scheme in which
heterogeneous ranks and mask-based secure aggregation compose.

**Method.**

1. **Assignment.** Client budgets give each client a prefix length, either
   static or drawn from the straggler model.
2. **Aggregation.** Column j is averaged over the clients whose prefix
   includes j [derived: exact in the shared basis].
3. **Masks.** The LightDP pairwise mask between clients i and j covers
   columns 1..min(r_i, r_j) only.
4. **Noise calibration.** Each column's noise variance is recalibrated from
   the number of honest clients covering that column. This uses `calibrate`
   with per-column H.
5. **Dynamic rank interaction.** Column 1 has the most coverage and therefore
   the best SNR. This motivates ordering components by importance so that
   prefixes cover the components that matter most.

**Hypotheses.**

- **H3.1** [hyp] Coverage averaging beats zero-padding (HetLoRA style) and
  truncation (train everyone at r_min) at equal total compute.
- **H3.2** [hyp] With prefix-scoped masks, LightDP loses no accuracy relative
  to the homogeneous case beyond what the reduced per-column coverage
  predicts.

**Baselines.** HetLoRA zero-padding, FlexLoRA SVD redistribution (our
re-implementation), homogeneous r_min, and homogeneous r_max as an oracle.

**Code changes.**

- A per-client rank prefix in `configure_fit`.
- Column-coverage averaging in `merge_upload`.
- A prefix-scoped mask generator in `privacy.py` with per-column calibration.
- Tests: mask cancellation with mixed prefixes, coverage-average exactness,
  and per-column privacy calibration.

**Caveat** (AGENTS.md): this remains a *simulation* of masking, and the result
is an aggregation-compatibility result, not a cryptographic protocol.

---

### C4 — Leakage audit of frozen-A and dynamic-rank adapter updates

**Claim.** This contribution is measurement, not a mechanism. It quantifies
reconstruction and membership leakage from a single client's adapter update
under three conditions:

- LoRA versus FFA-LoRA versus Dynamic FFA-LoRA.
- Ranks {2, 4, 8}.
- With and without vanilla DP or LightDP.

The study uses a convolutional backbone, which the existing inversion work
does not cover [lit].

**Threat model.** An honest-but-curious server sees one client's update for
one round, one batch and one local step (the worst case), then several local
steps. It knows the frozen backbone and the seed, so it knows A. Two
reconstruction targets:

- **Feature inversion:** recover layer3 activations by optimization.
- **Pixel inversion:** invert the public frozen backbone from the recovered
  features.

Membership inference uses loss thresholding on the final model.

**Hypotheses.**

- **H4.1** [hyp] B-only updates leak less than LoRA updates, measured by
  feature-reconstruction cosine and pixel PSNR or SSIM, at an equal number of
  local steps.
- **H4.2** [hyp] Leakage grows with the active rank.
- **H4.3** [hyp] LightDP at the project's ε pushes reconstructions to the
  level of an uninformed prior.

**Code changes.** A new `src/lightdp_fl/attacks/` package (with
`adapter_inversion.py`, which reuses the codec to obtain the exact upload
tensors) and a script under `scripts/`. Outputs go to
`results/experiments/<run-id>/attack/`.

**Ethics and reporting.** Use public CIFAR images only. Report negative
results as well.

---

### C5 — Evaluation substrate (enabler, required by C1–C4)

- **Datasets:**
  - CIFAR-10 (existing).
  - CIFAR-100.
  - A domain-shift set (for example a subset of DomainNet or Office-Home;
    confirm the license before downloading).
- **Non-IID settings:** Dirichlet α ∈ {0.1, 0.5, 1.0} and a pathological
  2-class split. The partition logic already exists [code].
- **Clients:** N ∈ {10, 50} with partial participation for N = 50.
- **Backbones:**
  - ResNet-18 adapters in `layer4` (existing).
  - `layer3` + `layer4` (new feature stage `layer2`).
  - ViT-S/16 or ViT-B/16 with LoRA on the qkv and proj layers at 224 px,
    for external validity.
- **Reporting:** mean ± std over 5 seeds; bytes-to-target and
  rounds-to-target; Pareto plots of accuracy against cumulative uplink. The
  existing collector already writes cumulative bytes [code].

---

## 6. Compute budget for one RTX 3090 (24 GB) [est]

These are planning estimates only. Replace them with a 2-round pilot per
backbone and record the measured seconds per round in the protocol.

| Workload | Why it is cheap or expensive | Planning estimate |
| --- | --- | --- |
| ResNet-18 `layer4` adapters, cached fp16 `layer3` features, 64 px, CIFAR | Backbone forward is cached; only `layer4` and the head train | Minutes per 30-round, 10-client run [est] |
| ResNet-18 `layer3`+`layer4` adapters | Larger cache (`layer2` output) and more trainable convolutions | Roughly 2–4× the above [est] |
| ViT-B/16 LoRA at 224 px, CIFAR-100, 10 clients × 1 local epoch | One full pass over the training set per round; AMP; batch 64–128 fits in 24 GB | Hours per 50-round run [est] |
| C4 inversion attacks | Per-image optimization, about 10³ steps | Minutes per image; 100 images per cell [est] |

**Rough run counts** [est]:

- C1: 4 mechanisms × 3 ε × 2 α × 5 seeds × 2 datasets × about 5 methods,
  roughly 1,200 short ResNet runs. Trim ε to {4} for CIFAR-100.
- C2: about 200 runs.
- C3: about 150 runs.
- ViT replication: only the headline cells, about 40 runs.

The ResNet-adapter path makes the sweep feasible on a single GPU. Use
`--gpu --gpu-fraction` to pack several simulated clients onto the card. Record
in each protocol that this is a same-host simulation.

---

## 7. Suggested order and milestones

1. **C5 minimum.** Add CIFAR-100 and the 5-seed harness, plus the baselines
   FedSA-LoRA and RoLoRA-lite. These are needed by everything else.
2. **C1.** Begin with the H1.1 negative result (cheap and decisive), then the
   debiased and SNR controllers.
3. **C2.** Recycling, built on the C1 controller.
4. **C4.** Can run in parallel with C2, since it only reads updates.
5. **C3.** Has the largest systems surface, so it comes last.
6. **ViT replication** of the headline C1 and C2 cells.

Each contribution gets its own protocol file under `docs/protocols/`,
following [TEMPLATE.md](../protocols/TEMPLATE.md). Fix the primary metric,
grid, seeds and stopping rule before running, as
[RESEARCH_STANDARDS.md](../RESEARCH_STANDARDS.md) requires.

---

## 8. Threats to validity and claims to avoid

- **Same-host simulation.** All federated runs are same-host simulations. Make
  no claims about wall-clock time on real networks; bytes are the
  communication metric.
- **Simulated privacy machinery.** LightDP masks are simulated and SMPC-DP is
  idealized. C1 and C3 establish *aggregation and accounting compatibility*,
  not cryptographic security.
- **Re-implemented baselines.** These must be labelled as such, with their
  hyperparameters tuned on the same budget as ours.
- **Rank controller hyperparameters.** The energy threshold, z and step must
  be selected on validation data only. Report sensitivity curves.
- **Novelty claims rest on searches made on 2026-12-08.** Repeat the search
  before submission. The SPRA-LoRA, FedRCA and DP-DyLoRA comparisons are the
  closest and must be read in full.
