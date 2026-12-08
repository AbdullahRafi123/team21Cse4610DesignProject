# Run configuration reference

Every key lives in `[tool.flwr.app.config]` of `pyproject.toml`. Each maps
to one `RunConfig` field (`local-epochs` ↔ `local_epochs`). Override keys
with a TOML file (`--run-config configs/adapters/ffa_lora.toml`) or inline
(`--run-config "adapter-method=\"ffa_lora\" image-size=64"`). Invalid
combinations fail at startup with a message naming the key.

## Experiment identity and output

| Key | Default | Meaning |
|---|---|---|
| `seed` | 2026 | Partitioning, validation split, local shuffling, model init, LoRA `A`, noise. |
| `tag` | `"auto"` | Run folder name; `auto` creates a unique UTC + machine ID. |
| `output-dir` | `results/experiments` | Records go to `<output-dir>/<machine-id>/<tag>/`. |
| `cache-dir` | `.cache/lightdp_flower` | CIFAR-10 and feature caches (never committed). |
| `git-track-results` | true | `git add` the canonical records after completion (no commit). |
| `resume` | false | Continue from this tag's checkpoint on the same machine. |
| `device` | `auto` | `auto`, `cpu`, `cuda`, or `cuda:N`. |

## Federation and data

| Key | Default | Meaning |
|---|---|---|
| `num-clients` | 5 (pyproject) | Must equal the number of SuperNodes. |
| `num-server-rounds` | 2 (pyproject) | Communication rounds. |
| `fraction-fit` | 1.0 | Fraction of clients per round (privacy methods require 1.0). |
| `round-timeout` | 300 | Seconds before a synchronous round fails. |
| `partition-method` | `iid` | `iid`, `label_shards`, or `dirichlet`. |
| `dirichlet-alpha` | 0.5 | Concentration for `dirichlet` (smaller = more skewed). |
| `validation-fraction` | 0.1 | Class-stratified holdout used for model selection. |
| `max-records-per-client` | 64 (pyproject) | Cap per client; 0 = full partition. |
| `client-data-mode` | `partitioned_cifar10` | Or `local_npz` with `FEDABBA_CLIENT_DATA` on each client. |
| `image-size` | 224 | Backbone input size; adapter methods require 32–128 (64 recommended). |
| `feature-batch` | 128 | Batch size for the one-time frozen-backbone pass. |
| `use-pretrained` | true | ImageNet ResNet-18 weights; `false` is a smoke-test fallback only. |

## Local training

| Key | Default | Meaning |
|---|---|---|
| `training-algorithm` | `fedavg` | `fedavg` (local SGD) or `clipped_fedavg` (per-example clipping at `clip`). |
| `local-epochs` | 1 | Local epochs per round. |
| `batch-size` | 32 | Local minibatch size. |
| `local-learning-rate` | 0.01 | Local SGD learning rate. |
| `local-momentum` | 0.9 | Local SGD momentum (optimizer state resets every round). |
| `head-lr-multiplier` | 1.0 | Adapter models only: the linear head trains at `head-lr-multiplier × local-learning-rate`; all other trainable parameters keep `local-learning-rate`. `1.0` is the original single-group optimizer. W2 uses it as a learning-rate control for the clip split. |
| `clip` | 1.0 | Per-example gradient L2 bound for `clipped_fedavg`. |

## Privacy research extensions

| Key | Default | Meaning |
|---|---|---|
| `method` | `no_dp` | `no_dp`, `vanilla_dp`, `smpc_dp` (idealized), `lightdp` (simulated masks). |
| `epsilon`, `delta` | 0.0, 1e-5 | Target research calibration (not a reviewed guarantee). |
| `client-update-clip` | 1.0 | L2 bound on each client's (upload-layout) delta. |
| `clip-groups` | `joint` | Private adapter runs: `joint` clips the whole delta (original behaviour). `head_adapter` clips the head and the adapter coordinates (`B`, plus `A` for `lora`) separately, to `C·√f` and `C·√(1−f)` with `C = client-update-clip` and `f = head-clip-fraction`. The clipped delta still has norm ≤ `C`, so the privacy calibration is unchanged. Requires a private `method` and `adapter-method` in `lora`, `ffa_lora`, `dynamic_ffa_lora`. |
| `head-clip-fraction` | 0.5 | `head_adapter` only: share `f` ∈ (0, 1) of the squared clip budget given to the head. |
| `max-colluders`, `max-stragglers` | 1, 1 | Threat-model bounds used by the calibration. |
| `simulate-stragglers` | true | Scheduled dropouts for local simulation. |

## Parameter-efficient adapters

| Key | Default | Meaning |
|---|---|---|
| `adapter-method` | `none` | `none` = hybrid CNN (original model). `lora`, `ffa_lora`, `dynamic_ffa_lora` = ResNet-18 layer4 with LoRA. `head_only` = the same model with `B` fixed at zero, so only the linear head is trained and sent (the control for all adapter methods). |
| `lora-rank` | 8 | Static rank; the **maximum** rank for `dynamic_ffa_lora`. |
| `lora-alpha` | 16.0 | Scaling `α / lora-rank` for all methods. |
| `rank-init` | 2 | Dynamic: initial allocated and trainable rank per layer. |
| `rank-step` | 2 | Dynamic: components added when a layer saturates. |
| `rank-min` | 1 | Dynamic: minimum trainable components per layer. |
| `rank-energy-threshold` | 0.95 | Dynamic: a layer grows when all allocated components are needed to reach this share of squared importance. |
| `rank-freeze-tolerance` | 0.05 | Dynamic: freeze a component whose relative change since the previous update is below this. |
| `rank-warmup-rounds` | 3 | Dynamic: first round at which the schedule may act. |
| `rank-update-interval` | 2 | Dynamic: rounds between schedule updates. |
| `rank-policy` | `energy` | Dynamic: `energy` uses raw column energy and drift (original rule). `debiased` subtracts the known DP noise energy accumulated in each `B` column and freezes components whose change is indistinguishable from noise. Identical to `energy` without DP. See [DYNAMIC_FFA_LORA.md §6](DYNAMIC_FFA_LORA.md#6-interaction-with-the-privacy-extensions). |
| `rank-noise-z` | 2.0 | Dynamic, `debiased` only: significance margin in noise-energy standard deviations. |
| `adapter-seed` | -1 | Seed of the frozen random LoRA `A` (layer name is mixed in). `-1` uses `seed`, which reproduces earlier runs. Any other value changes only `A`; the head, data split, shuffles and noise still follow `seed`. |

Changing `adapter-method` changes the model and the feature cache. Results
from `none` and from the adapter methods are therefore not a controlled
comparison (see [DYNAMIC_FFA_LORA.md](DYNAMIC_FFA_LORA.md)).
