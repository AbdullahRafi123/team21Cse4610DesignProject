# Dynamic FFA-LoRA: method specification

**Status:** proposed method, implemented and unit-tested; **no experimental
results yet.** Everything below describes the design and the planned
evaluation. None of it is a measured outcome. The study protocol is
[protocols/2026-12_dynamic_ffa_lora.md](protocols/2026-12_dynamic_ffa_lora.md).

## 1. Lineage

| Role | Work | What this project takes from it |
|---|---|---|
| Foundation | FedAvg — McMahan et al., AISTATS 2017 | Client local SGD + example-weighted server averaging (unchanged Flower strategy). |
| Foundation | LoRA — Hu et al., ICLR 2022 | Frozen pretrained weight `W` plus a trainable low-rank update `ΔW = (α/r)·B·A`, with `B` initialized to 0. |
| Base paper | FFA-LoRA — Sun et al., ICLR 2024 | Freeze `A` at its random initialization and train only `B`. Server averaging of `B` is then exact: `mean(B_k)·A = mean(B_k·A)`. |
| Motivation | Fed-DLoRA — Li et al., arXiv 2604.24103 (2026) | The general idea that the LoRA rank should change over federated training. Fed-DLoRA jointly optimizes rank, vehicle selection and bandwidth for wireless IoV. This project does **not** re-implement that optimizer. |
| This work | Dynamic FFA-LoRA | A server-side rank schedule inside FFA-LoRA's frozen-`A` framework. |

Full citations: [REFERENCES.md](REFERENCES.md).

## 2. Why rank adaptation fits FFA-LoRA

Standard LoRA in FedAvg averages `A` and `B` separately. Because
`mean(B_k)·mean(A_k) ≠ mean(B_k·A_k)`, the aggregate is not the average of
client updates. FFA-LoRA removes this mismatch by sharing one frozen `A`.

The frozen `A` also gives each rank-one component `b_i a_iᵀ` a **fixed
direction in input space**. Only `b_i` changes. So we can:

* **grow** a layer by appending a component whose `b_i = 0`, which leaves the
  model's function unchanged (no warm-start penalty);
* **freeze** a component by stopping training and upload of `b_i`, while
  keeping it in the model, which again leaves the function unchanged;
* score a component by `e_i = ‖b_i‖·‖a_i‖`, the Frobenius norm of its
  rank-one term.

None of these holds for standard LoRA, where `A` moves and components mix
between rounds.

## 3. Model used in this project

The thesis applies the method to the existing CIFAR-10 pipeline
([`adapters/resnet.py`](../src/lightdp_fl/adapters/resnet.py)):

```
pixels ─► ResNet-18 conv1…layer3 (frozen, ImageNet weights) ─► cached fp16 activations
       ─► ResNet-18 layer4 (frozen weights + LoRA on all 5 convolutions)
       ─► global average pool ─► Linear(512 → 10) head (trained, communicated)
```

* Caching at the layer3 boundary keeps the project's existing design, in
  which each client runs the expensive frozen backbone once, and still leaves
  a pretrained stage for the adapters to modify.
* layer4 BatchNorm stays frozen in inference mode with pretrained
  statistics. So clients never create private running statistics that
  FedAvg would not aggregate.
* `image-size` defaults to 64 for adapter runs: layer3 output is 256×4×4,
  about 0.74 GB of fp16 cache for all of CIFAR-10. At 224 px the cache would
  be about 9 GB, so `config.validate()` limits adapter runs to ≤ 128 px.
* `A` uses a CPU generator seeded by `(seed, "lora-A", layer name)`. The
  server and every client build bit-identical `A` with no communication.
* The scaling `α / lora-rank` uses the **maximum** rank for every method.
  Growing the rank therefore never rescales existing components.

## 4. What each method communicates

Each round, per client, at `lora-rank = 8` (counts come from the code, see
`ParameterCodec.describe`; bytes are float32 payload only):

| Method | Download | Upload | Parameters uploaded |
|---|---|---|---:|
| `lora` | head + A + B | head + A + B | 156,682 (≈ 627 KB) |
| `ffa_lora` | head + B | head + B | 25,610 (≈ 102 KB) |
| `dynamic_ffa_lora` | head + B[:, :allocated] | head + B[:, trainable] | 5,130 + 512·Σℓ trainableℓ |

For layer4 convolutions, `A` has `C_in·k·k` columns but `B` has only
`C_out` rows. Dropping `A` therefore cuts upload by about 6× here, more than
the "halves" reported for transformer layers in the FFA-LoRA paper. At
initialization (`rank-init = 2` in all 5 layers), Dynamic FFA-LoRA uploads
10,250 parameters (≈ 41 KB). These figures are arithmetic from the
architecture. Measured traffic is recorded per round in `train_rounds.csv`.

## 5. Rank schedule (server side)

Implemented in [`adapters/rank.py`](../src/lightdp_fl/adapters/rank.py) and
unit-tested in `tests/test_rank_controller.py`. For each adapted layer, every
component is **inactive** (`i ≥ allocated`, `b_i = 0`), **trainable**, or
**frozen**. All layers start with `allocated = trainable = rank-init`.

After aggregating round `t`, if `t ≥ rank-warmup-rounds` and
`(t − rank-warmup-rounds) mod rank-update-interval = 0`:

1. **Freeze converged directions.** For each trainable component that has
   trained for at least one interval, compute the relative drift
   `‖b_i(t) − b_i(t′)‖ / ‖b_i(t)‖` since the previous update `t′`. Freeze it if
   the drift is below `rank-freeze-tolerance`. At least `rank-min` components
   stay trainable; the ones that changed most are kept.
2. **Grow saturated layers.** Sort the allocated components' squared
   importances `e_i²`. If every component is needed to reach the fraction
   `rank-energy-threshold` of their sum, the layer uses all its capacity.
   Allocate `rank-step` new components (up to `lora-rank`) and make them
   trainable.

Properties (each covered by tests):

* The schedule is deterministic and uses only the aggregated global `B`.
  Clients receive it as a JSON plan in the round config.
* Growing and freezing both leave the model's function unchanged.
* A freshly grown component starts at zero importance. So a layer cannot
  grow again until its newest directions carry a significant share of
  energy, which limits runaway growth.
* Frozen columns are bit-identical before and after aggregation.
* The controller state (plan, ages, last snapshot, event log) is
  checkpointed, so `resume` continues the same schedule.

Clients enforce the plan with a gradient mask on `B` columns. The mask is
applied after `backward()` and to per-example gradients in `clipped_fedavg`,
so frozen components also don't use any clipping budget.

## 6. Interaction with the privacy extensions

All adapter methods compose with `method = vanilla_dp | smpc_dp | lightdp`.
The client clips and noises its delta **in the upload layout**, so only the
communicated adapter/head coordinates are perturbed. FFA-LoRA's original
motivation includes DP fine-tuning. The project's privacy calibration remains
a research calibration that has not received formal review, and LightDP and
SMPC-DP remain simulations (see [FEDERATED_METHODS.md](FEDERATED_METHODS.md)).
Under dynamic rank, the dimension of the noised vector changes between rounds.
The calibration is per-coordinate and clip-based, so it is unaffected, but
this should be stated in any write-up.

**Noise bias in the rank schedule (research contribution C1).** The private
strategy adds each round's mean protected delta to the global `B`, so DP noise
accumulates in every trainable column. For a column with `C_out` coordinates,
`E‖b̂_i‖² = ‖b_i‖² + C_out·V_i`. Here `V_i` is the sum of the per-round
aggregate noise variances (`privacy.aggregate_noise_variance`) over the rounds
in which the column was trained. The same bias inflates the drift between
schedule updates. The original `rank-policy = energy` ignores this. The
predicted failure (hypothesis H1.1, not yet measured) is that under DP the
energy spectrum flattens, so layers grow to `lora-rank`, and drift stays
high, so nothing freezes.

`rank-policy = debiased` subtracts the expected noise energy plus a margin of
`rank-noise-z` chi-square standard deviations. It freezes a component when its
excess change is below either the relative tolerance or that noise margin. The
inputs are the aggregated (already privatized) `B`, the public seeded `A`, and
mechanism constants known to the server, so the schedule is post-processing
and spends no extra privacy budget. This statement is about the simulated
mechanisms; it is not a cryptographic guarantee. `rank_schedule.csv` records
the policy, the round's aggregate noise variance, the raw importance, the
debiased signal energy and the accumulated noise per column. See
[research/2026-12-08_research_gaps_and_contributions.md](research/2026-12-08_research_gaps_and_contributions.md)
(C1) and [protocols/2026-12_c1_dp_aware_rank.md](protocols/2026-12_c1_dp_aware_rank.md).

## 7. Evaluation plan (to be run, not results)

Questions, each comparing `lora`, `ffa_lora`, `dynamic_ffa_lora` at the same
maximum rank, data partition, rounds, optimizer and clients:

1. **Communication cost:** cumulative uplink/downlink bytes to reach a target
   validation accuracy, and in total (`train_rounds.csv`).
2. **Convergence speed:** rounds to reach the target validation accuracy
   (`history.csv`).
3. **Accuracy:** final test accuracy of the validation-selected checkpoint
   (`final_metrics.json`, test evaluated once).
4. **Rank behavior:** per-layer allocated/trainable rank over time
   (`rank_schedule.csv`).

Run with `python scripts/run_adapter_suite.py --seeds … --rounds 30`. Use at
least three seeds and both IID and Dirichlet partitions for confirmatory
claims. `scripts/collect_results.py` writes
`results/summary/adapter_accuracy_vs_rounds_and_uplink.png`.

## 8. Known limitations and open questions

* The schedule's thresholds are heuristics with defaults that are not yet
  tuned. A sensitivity study over `rank-freeze-tolerance` and
  `rank-energy-threshold` belongs in the protocol.
* Frozen components are never re-activated.
* Rank is chosen per layer but identically for all clients. Heterogeneous
  client ranks, as in Fed-DLoRA's device-aware setting, are out of scope.
* Byte counts are array payloads. They exclude Flower/gRPC serialization
  overhead, the JSON rank plan (< 200 bytes), and TLS.
* The hybrid-CNN baseline (`adapter-method = none`) uses a different model.
  Its accuracy is context, not a controlled comparison with the adapter
  methods.
