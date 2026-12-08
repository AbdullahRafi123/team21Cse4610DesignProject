# Second-wave gap screen: low-hanging contributions

*Status: proposal, 2026-12-08. This screen follows
[the first-wave portfolio](2026-12-08_research_gaps_and_contributions.md)
(C1–C5). It looks for gaps that existing code and data can reach quickly. It
reports no confirmatory result. The labels are those of the first-wave
document, plus one new label:*

| Label | Meaning |
| --- | --- |
| **[lit]** | Stated by the cited paper. Read only through a search summary or abstract; read the full text before citing. |
| **[code]** | True of this working tree (uncommitted changes on top of `969f2b7`). Check by reading the named file. |
| **[obs]** | Computed on 2026-12-08 from the exploratory, single-seed P1 runs `results/experiments/adnan-samir-windows-amd64-cae839b9/20261208T_c1_regime_*`. Each is one seed (2026), 16 rounds, no DP. **Not a result**: it only motivates a hypothesis. |
| **[derived]** / **[hyp]** / **[est]** | As in the first-wave document. |

**Citations.** Several arXiv ids below are 2026 numbers (for example
`2601.*`, `2606.*`, `2608.*`, `2609.*`, `2610.*`). They came from search
results and their metadata looked inconsistent in places. Confirm the
authors, title, version and date of each before it enters
[REFERENCES.md](../REFERENCES.md).

---

## 1. New evidence since the first wave

The P1 regime search (described in
[the C1 protocol](../protocols/2026-12_c1_dp_aware_rank.md)) covered `head_only`
and `ffa_lora`, with 256 or 1,024 records per client, learning rate 0.01 or
0.05, and 1 or 3 local epochs. It produced four observations that change the
screen:

| # | Observation | Label |
| --- | --- | --- |
| E1 | Best validation accuracy differs by less than 1 pp between head-only and FFA-LoRA in 5 of 8 cells. Head-only is ahead by 1.46 and 1.40 pp in the two 256-record, lr 0.05 cells. FFA-LoRA is ahead only at 1,024 records, lr 0.05, 3 epochs: 77.14 vs 75.30 (+1.84 pp). Head-only uploads about 5× fewer values (5,130 vs 25,610 for FFA-LoRA r = 8, head included [code]). | [obs] |
| E2 | At lr 0.05, head-only validation **loss** grows while accuracy stays flat. In the 1,024-record, 3-epoch cell the minimum loss is 5.31 and the final loss 6.30, against 0.75 and 0.77 for FFA-LoRA. The head weight Frobenius norm at the final round is 33.6 for head-only vs 14.0 for FFA-LoRA. | [obs] |
| E3 | Best-to-final accuracy drops reach 4.64 pp for head-only (256 records, lr 0.05, 1 epoch). They range from 0.56 to 4.64 pp for head-only and from 0.00 to 1.72 pp for FFA-LoRA. Best rounds are often far before round 16. | [obs] |
| E4 | The final-round `B` norm in FFA-LoRA ranges from 0.34 (256 records, lr 0.01, 1 epoch) to 15.1 (1,024 records, lr 0.05, 3 epochs), against head norms of 2.3 and 14.0. These are Frobenius norms of the *final weights* from one seed, not the per-round client update norms that clipping acts on; no per-group update norm was logged before the W2/W3 change. They suggest, but do not show, that `B`'s share of the clipped update varies strongly across regimes. | [obs] |

And one fact about the code that the screen turned up:

| # | Fact | Label |
| --- | --- | --- |
| E5 | The frozen `A` matrices come from `stable_seed(seed, "lora-A", layer)` (`adapters/lora.py`). `seed` is the run seed. The same run seed also drives the head initialization (`model.py`), the client shuffles (`training.py`) and the noise. Seed-to-seed variance therefore cannot separate a "lucky `A`" from a lucky data order. | [code] |

## 2. Screening method

Three read-only literature scouts (evaluation, privacy, systems) checked
12 candidates. On 2026-12-08 I checked three more myself: the `A`-seed
variance, Byzantine-robust FFA aggregation, and a combined check of the
late-round decline. The scouts used about 50 web searches in total. They read
summaries and abstracts only.

Each candidate is scored on four integer axes from 0 to 2. The scores are a
judgement, not a measurement.

- **Novelty**: 0 = pre-empted, 1 = narrow (a specific combination not found), 2 = clear.
- **Effort**: 2 = existing code plus a config change or about 50 lines; 1 = new module or dataset; 0 = new infrastructure.
- **Payoff**: 2 = could carry a workshop paper or a thesis chapter by itself; 1 = a section or ablation; 0 = a footnote.
- **Fit**: 2 = runs on the current pipeline and data; 1 = needs a new dataset or GPU; 0 = off-thesis.

## 3. Screen

| ID | Candidate | Novelty | Effort | Payoff | Fit | Σ | Decision |
| --- | --- | :-: | :-: | :-: | :-: | :-: | --- |
| A1 | Federated linear-probe control vs conv LoRA/FFA under client-level DP, reported per uplink byte | 1 | 2 | 2 | 2 | **7** | **W1** |
| B2 | Clip split, head vs `B` (group-wise clipping) | 1 | 2 | 1 | 2 | **6** | **W2** |
| new | `A`-seed variance decomposition (separate `adapter-seed`) | 1 | 2 | 1 | 2 | **6** | **W3** |
| A2 | Head-norm growth, overconfidence and late-round decline in federated linear probing | 0 | 2 | 1 | 2 | 5 | **W4** (diagnostic section) |
| A4 | LoRA placement across ResNet stages | 1 | 1 | 1 | 2 | 5 | **W5** (needs GPU) |
| S-C1 | Frozen-column downlink cache for dynamic rank | 1 | 2 | 0 | 2 | 5 | **W6** (engineering, free) |
| A3 | Optimal rank vs Dirichlet α (and DP) | 1 | 1 | 1 | 2 | 5 | fold into C1/C5 as an axis |
| B4 | Utility loss from dropouts under simulated pairwise masks | 0 | 2 | 1 | 2 | 5 | thesis evaluation section only |
| S-C3 | FedBN (local `layer4` BN) with conv LoRA under feature shift | 1 | 1 | 2 | 1 | 5 | park: medium-term, needs a feature-shift dataset |
| S-C2 | Local private head (personalization) under DP | 0 | 2 | 1 | 2 | 5 | baseline only, not a contribution |
| B3 | Membership inference vs rank / frozen `A` | 1 | 0 | 1 | 1 | 3 | fold into C4 |
| B1 | Server-oblivious secret `A` seed | 1 | 1 | 0 | 1 | 3 | park: heuristic, does not change the DP guarantee |
| S-C4 | Server momentum under DP | 0 | 2 | 0 | 1 | 3 | drop |
| new | Byzantine-robust aggregation of FFA `B` | 0 | 0 | 1 | 0 | 1 | drop (see note) |

Notes on the dropped and parked rows:

- **S-C2** is pre-empted in principle by
  [CENTAUR](https://arxiv.org/abs/2309.05505),
  [SDFLoRA](https://arxiv.org/abs/2601.11219) and the ICML 2025
  private-personalization line [lit].
- **S-C4** is pre-empted by [DP-FedLoRA](https://arxiv.org/abs/2509.09097),
  which compares FedAvgM and FedAdam [lit].
- **Byzantine-robust aggregation** is crowded:
  [Horus](https://arxiv.org/abs/2508.03579),
  [Safe-FedLLM](https://arxiv.org/abs/2601.07177) and
  [TinyGuard](https://arxiv.org/abs/2602.02615) [lit]. One remark is worth
  keeping: Horus scores clients with features of the **`A`** projection
  [lit]. Under FFA-LoRA every client's `A` is identical, so that signal is
  gone [derived]. That is a one-line limitation to mention, not a project.
- **B1**: the DP guarantee never depends on `A` being secret. Hiding `A` is a
  heuristic, and an adaptive server may recover its column space from many
  rounds of `B` [lit: [IPFed](https://arxiv.org/abs/2405.03955) warns that
  repeated random projections leak]. The nearest prior work is
  [FedRP](https://arxiv.org/abs/2509.10041) [lit].

## 4. Shortlist

### W1 — When do convolutional adapters beat a federated linear probe under client-level DP?

**Gap.** Federated PEFT papers use linear probing as a lower bound:
[FedPEFT](https://arxiv.org/abs/2210.01708),
[2407.11573](https://arxiv.org/abs/2407.11573) and
[OvA-LP](https://arxiv.org/abs/2511.05028) [lit]. Centralized DP work compares
linear probing with fine-tuning ([Ke et al.](https://arxiv.org/abs/2402.18905))
[lit]. The scouts found no matched comparison of federated linear probing with
conv LoRA, FFA-LoRA and dynamic-rank FFA-LoRA under client-level DP that
accounts for uplink bytes. Do **not** claim that federated LoRA papers
routinely omit this control: that was not checked systematically.

**Hypothesis [hyp].** Without DP, adapters beat head-only only when local
updates are large (more records, more local epochs, higher learning rate; E1).
Under DP noise, head-only gains relative to the adapters. It uploads about 5×
fewer coordinates, so at a fixed noise multiplier per coordinate its update
has a higher signal-to-noise ratio [derived from the first-wave G2].

**Why it is low-hanging.** `head_only` already exists [code]. The running
sweep `20261208T_c1_dp_rank_v1` is designed so that:

- its `regime` stage tests the no-DP gap (seed 2029, min-gap 2 pp);
- its `confirm` stage re-tests it on seeds 2027 and 2028;
- its `noise` stage runs head-only, FFA-LoRA and both dynamic policies at four
  noise levels.

The only additions needed are a real-ε arm (requires the 3090 regime of the C1
protocol), Dirichlet α ∈ {0.1, 0.5, 1.0}, and the accuracy-per-byte curves.

**Falsifiers.**

- Across ≥ 3 seeds, FFA-LoRA beats head-only by well over the seed SE in most
  cells (a positive result for adapters, reported as such).
- The gap stays flat across noise levels.

**Output.** This is a deflationary or boundary-mapping paper: "frozen
ImageNet ResNet-18 + CIFAR-10: a federated linear probe is the baseline to
beat". It is publishable only with multi-seed evidence and full byte and DP
accounting.

### W2 — Clip split between the head and `B`

**Gap.** Group-wise clipping is established for DP-SGD:
[He et al. 2212.01539](https://arxiv.org/abs/2212.01539) report that fixed
per-group clips often underperform, while adaptive clips match or beat flat
clipping [lit].

- [Component-aware DP for speech LLMs](https://arxiv.org/abs/2609.11762)
  splits the budget across LoRA matrices [lit].
- [Layer-wise noise injection](https://arxiv.org/abs/2509.04232) reports that
  the ResNet-18 FC head is noise-insensitive [lit].
- [DP-FedLoRA](https://arxiv.org/abs/2509.09097) noises the LoRA matrices
  jointly, with no separate head treatment [lit].

No paper was found on head-vs-`B` allocation under client-level (delta) DP
with FFA-LoRA.

**Mechanism [derived].** Suppose the client delta is clipped per group, with
the head clipped to `C_h` and `B` to `C_b`, and one Gaussian noise multiplier
is used. Then the sensitivity is `√(C_h² + C_b²)`, so the accountant is
unchanged at equal total sensitivity. With one isotropic Gaussian mechanism,
the only free knob is the clip split `f` (`C_h = C·√f`, `C_b = C·√(1−f)`);
per-group noise is equivalent to it only up to rescaling. E4 suggests, from a
final-weight proxy, that the `B` share varies widely across regimes [obs]. A
joint clip scales both groups by the same factor, so it keeps each group's
natural share of the budget, whether or not that share suits the noise. The
per-round group norms that W2 needs are measured first, in W3 (protocol
revision 2).

**Design.** Compare four arms at equal (ε, δ):

- one joint clip (the current behaviour);
- a static split proportional to the parameter count;
- a static split proportional to the measured no-DP group norms;
- an adaptive split from the previous round's privatized group norms. This is
  post-processing, so it costs no extra budget.

Report the per-group norm trace first. If the head does not dominate, stop.

**Effort.** About 60 lines in the client clipping path plus tests that the
accounting is unchanged. It touches `src/lightdp_fl/`, so it **must wait
until the running sweep finishes**: the code fingerprint would refuse a
resume.

**Falsifiers.**

- The gain is within seed SE.
- Tuning the joint clip `C` alone matches the best split.

### W3 — How much of FFA-LoRA's variance is the random `A`?

**Gap.** [FedSVD](https://arxiv.org/abs/2505.12805) reports FFA-LoRA at
55.6 ± 8.6 across 5 runs, against 66.3 ± 2.9 with a PiSSA-initialized fixed
`A` [lit]. [DEeR](https://arxiv.org/abs/2410.12926) calls FFA-LoRA very
sensitive to initialization [lit]. The FFA-LoRA paper itself reports that an
orthogonal `A` is slightly better ([2403.12313](https://arxiv.org/abs/2403.12313))
[lit]. No study was found that **isolates** the `A` draw from data and
training seeds.

**Why it matters here.** E5 [code]: one seed drives `A`, the data order, the
head initialization and the noise. Every multi-seed claim in C1–C4 mixes
these sources. Under dynamic rank, the frozen components are directions of
that random `A`, so the draw also affects which components survive [derived].

**Design.**

1. Add an optional `adapter-seed` key. The default is the run seed, so this
   is backwards compatible and earlier runs stay comparable.
2. Run a crossed design: 5 adapter seeds × 3 data seeds, for FFA-LoRA r ∈
   {2, 8} and dynamic-energy. This is 45 runs at the P1 scale, about 1 CPU-day
   [est from P1 at about 70–150 s per run; check].
3. Decompose the variance with a random-effects ANOVA.
4. Optional arm: orthogonal vs Gaussian `A`.

**Falsifiers.**

- The adapter-seed variance component is ≤ the data-seed component.
  This is still useful to report, because it licenses pooling seeds.

**Effort.** About 15 lines plus a config row. It touches `src/`, so it waits
for the sweep.

### W4 — Overconfidence and late decline in federated linear probing (diagnostic)

**Status.** The general phenomenon is pre-empted:

- [FedFN](https://arxiv.org/abs/2311.13267) covers classifier and feature
  norm bias under FedAvg on a pretrained ResNet-18 [lit].
- [NUCFL](https://arxiv.org/abs/2409.04901) covers heterogeneity-driven
  overconfidence [lit].
- [FL²oRA](https://arxiv.org/abs/2512.04305) finds that LoRA preserves
  calibration better than prompt tuning [lit].
- [CCVR](https://arxiv.org/abs/2106.05001) blames the classifier [lit].

**Why keep it.** E2 and E3 bear directly on W1:

- Head-only "wins" or "loses" depending on whether we select by accuracy or by
  loss.
- The best round is often early.

So W1 needs a principled selection and stopping rule. That makes this a
section of the W1 paper, not a contribution.

**Design.**

1. Log the head norm, ECE and NLL per round. ECE requires a small
   evaluation addition.
2. Ablate:
   - weight decay on the head;
   - server LR decay;
   - logit normalization ([SphereFed](https://arxiv.org/abs/2207.09413)-style);
   - post-hoc temperature scaling.
3. Report whether the head-only vs FFA gap in W1 survives each.

**Falsifier.** Temperature scaling alone restores the NLL, and the accuracy
gap is unchanged. Then E2 is calibration only and irrelevant to W1.

### W5 — Where should LoRA go in a federated ResNet?

**Gap.** The closest CNN prior work is
[FLoCoRA](https://arxiv.org/abs/2406.14082), which uses all convolutions of a
ResNet-8 [lit]. Layer allocation exists for transformers:
[Fed-pilot](https://arxiv.org/abs/2410.10200) and
[FedQuad](https://arxiv.org/abs/2506.01001) [lit]. No stage-wise
(`layer1`…`layer4`, conv vs downsample) study of federated LoRA on a
pretrained ResNet was found.

**Cost.** Placing adapters before `layer4` invalidates the cached `layer3`
features [code], so each placement re-runs the backbone. Run it on the 3090
only.

**Falsifier.** The head alone matches every placement, which E1 already
suggests at this scale. Run W5 only if W1 finds a regime where `B` matters.

### W6 — Frozen-column downlink cache (engineering)

In dynamic rank, a frozen component of `B` never changes again. The server
need not resend it, and a returning client can cache it [derived]. This
reduces downlink bytes but is not novel: LoRA-A², FLASC, DoCoFL, FedSRD and
EcoLoRA cover related caching or sparsity [lit, from the systems scout]. Ship
it as a byte-accounting improvement and report downlink and uplink separately
(first-wave G7). Do not claim it as a contribution.

## 5. How this changes the plan

1. **No new standalone contribution beats C1.** The second wave mainly adds
   **controls and methodology**: W1 (linear probe), W3 (`A`-seed) and W4
   (selection rule). Without them, C1–C4 claims are vulnerable to a reviewer
   asking "does the adapter matter?" and "is that the `A` draw?".
2. **The cheapest publishable bundle** is W1 + W2 + W3, with W4 as a section:
   "Convolutional adapters vs federated linear probing under client-level DP:
   a controlled study". W1's no-DP and noise-level arms are already running in
   `20261208T_c1_dp_rank_v1`. W2 and W3 each need under 100 lines of code.
3. **Order.**
   1. Let the sweep finish and analyse it.
   2. Then, in one code change (one new code fingerprint), add W3's
      `adapter-seed` and W2's group clipping with tests.
   3. Run W3 on CPU.
   4. Run W1 at real ε and W2 on the 3090. (Revised 2026-12-08: a CPU-scale
      W2 noise-model screen runs after W3, gated on W3's measured norms;
      see the W2/W3 protocol.)
4. **Gate.** If the sweep's `regime` stage ends `no_eligible_group`, the
   adapters do not matter at the CPU scale. W1 then becomes the headline (a
   deflationary result), and W5 and S-C3 are deprioritized.

## 6. Threats and claims to avoid

- E1–E4 are single-seed, exploratory and no-DP. Do not quote them as findings.
  They are recorded here only to explain why candidates were ranked.
- Novelty verdicts rest on about 50 searches over summaries. "Not found" is
  not "does not exist". Run a targeted full-text check before writing any
  related-work claim.
- W2's accounting argument assumes a single Gaussian mechanism over the
  concatenated, group-clipped delta. Re-derive it for LightDP (simulated
  pairwise masks) and the idealized SMPC baseline. Do not present either as
  production secure aggregation.
- W1 is a deflationary result for this backbone, dataset and scale. It does
  not say adapters are useless in general.
- Client-level DP with 10 clients does not learn at meaningful ε (C1 pilot),
  so W1's and W2's DP arms at ε ≥ 1e2 are noise-level studies, not DP claims.
  A DP claim needs many more simulated clients (N = 100–1000) or record-level
  DP. Added 2026-12-08 after a peer critique.
- CIFAR-10 at 64 px on an ImageNet ResNet-18 sits close to the regime where
  a linear probe suffices, so a deflationary outcome is predictable. For the
  3090 plan, a domain-shifted dataset (CIFAR-100 at least, ideally one far
  from ImageNet) is worth more than more records or epochs [inferred].
