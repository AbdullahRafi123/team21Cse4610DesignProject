# Software architecture

This page maps the maintained code in `src/lightdp_fl/` to the research
design. Method details are in [FEDERATED_METHODS.md](FEDERATED_METHODS.md)
(FedAvg and privacy) and [DYNAMIC_FFA_LORA.md](DYNAMIC_FFA_LORA.md) (adapters).

## Research structure

```
configs/                 run-config overrides (TOML), one file per named setup
  full_no_dp.toml        hybrid-CNN FedAvg baseline (30 rounds, 50 clients)
  full_lightdp.toml      hybrid-CNN LightDP extension
  adapters/              lora / ffa_lora / dynamic_ffa_lora (ResNet-18 layer4)
docs/
  ARCHITECTURE.md        this page
  CONFIGURATION.md       every run-config key, default, and meaning
  FEDERATED_METHODS.md   FedAvg, clipped FedAvg, privacy extensions
  DYNAMIC_FFA_LORA.md    LoRA / FFA-LoRA / Dynamic FFA-LoRA specification
  REFERENCES.md          citations for methods, datasets, weights, frameworks
  RESEARCH_STANDARDS.md  reproducibility and reporting rules
  USAGE.md, TEN_CLIENT_LAB.md   how to install and run
  protocols/             pre-registered study protocols (TEMPLATE.md + studies)
  analysis/              dated analyses of completed runs
launchers/               OS launchers and the same-host ten-client lab
scripts/                 thin entry points: suites, resume, network runs, collection
src/lightdp_fl/          the Flower application (below)
tests/                   fast invariants; no downloads, no full training
results/experiments/     generated run records (machine-partitioned)
results/archive/, notebooks/   historical records; never edited
```

## Package map

```
lightdp_fl/
  config.py        RunConfig: one dataclass field per Flower run-config key; validation
  data.py          CIFAR-10 split/partition, frozen ResNet-18 feature caches
                   (stage "pooled" for the hybrid CNN, "layer3" for adapters)
  model.py         HybridClassifier, build_model(cfg) factory, flat-vector helpers
  adapters/
    lora.py        LoRAConv2d: frozen conv + (α/r)·B·A; seeded A; B-column masks
    resnet.py      ResNetAdapterClassifier: LoRA layer4 + head over cached layer3
    codec.py       ParameterCodec: global / download / upload layouts per method
    rank.py        RankController + RankPlan: Dynamic FFA-LoRA schedule
  training.py      local SGD loops (plain and per-example clipped), privacy
                   protection of upload-layout deltas, centralized evaluation
  privacy.py       zCDP calibration, Vanilla/SMPC/LightDP noise, straggler schedule
  strategy.py      StandardFedAvgStrategy / PrivateFedAvgStrategy: layouts,
                   aggregation, rank control, communication accounting, checkpoints
  server_app.py    ServerApp: provenance, data loading, evaluation, strategy choice
  client_app.py    ClientApp: local data, download → train → upload
  experiments.py   shared suite runner: base config, federation profile, verification
  flower_cli.py    locating and invoking the `flwr` CLI
  progress.py, run_tracking.py   progress files, machine and run identities
  prepare_data.py, pixel_probe.py  standalone tools
```

## One federated round

```mermaid
sequenceDiagram
    participant S as ServerApp / strategy
    participant C as ClientApp (each client)
    S->>S: round-start global state (global layout)
    S->>S: RankController.plan (dynamic only)
    S->>C: download = codec.download(global, plan) + fit config (+ rank_plan JSON)
    C->>C: codec.load_download → set B-column masks
    C->>C: local SGD on trainable params only (masked B grads)
    C->>C: upload = codec.upload(model, plan)
    opt privacy method
        C->>C: clip + noise delta(upload − round-start upload)
    end
    C->>S: upload arrays, num_examples, metrics
    S->>S: aggregate in upload layout (weighted FedAvg or uniform private mean)
    S->>S: merged = codec.merge_upload(round-start, aggregate, plan)
    S->>S: RankController.update(round, B of merged)  (dynamic only)
    S->>S: write train_rounds.csv, rank_schedule.csv, checkpoint
    S->>S: evaluate_fn(merged) on validation; test once at the last round
```

The **global layout** (what is checkpointed and evaluated) never contains
frozen pretrained weights. For the FFA variants it does not contain `A`
either. `A` is regenerated from the run seed wherever it is needed.

## Design invariants (enforced by tests)

| Invariant | Test |
|---|---|
| LoRA with `B = 0` reproduces the pretrained layer; `ΔW = (α/r)BA` matches the dense kernel | `test_lora.py` |
| `A` is identical across processes for the same seed; FFA keeps it frozen | `test_lora.py` |
| Frozen BatchNorm statistics never change during local training | `test_lora.py` |
| Clipped training updates only trainable adapter coordinates | `test_lora.py` |
| Uploads contain exactly the planned trainable columns; inactive columns stay 0 | `test_adapter_federation.py` |
| Frozen columns are unchanged by aggregation | `test_adapter_federation.py` |
| Resume restores the rank schedule | `test_adapter_federation.py` |
| Rank growth/freezing rules and `rank-min` | `test_rank_controller.py` |
| `pyproject.toml` defaults, configs, and `RunConfig` agree | `test_config.py` |
| Old checkpoints remain resumable after new config keys are added | `test_config.py`, `test_strategy_resume.py` |

Run them with `python -m pytest` (needs `pip install -e .[test]`).

## Extending the project

* **New config key:** add a field to `RunConfig` (with a default and
  validation), the kebab-case key to `[tool.flwr.app.config]` in
  `pyproject.toml`, and a row to [CONFIGURATION.md](CONFIGURATION.md).
  `test_config.py` fails if the first two disagree. Resume stays compatible
  if the default reproduces the previous behavior.
* **New adapter method:** add it to `ADAPTER_METHODS`, decide its layouts in
  `ParameterCodec`, and add it to `scripts/run_adapter_suite.py` and the
  ten-client launchers.
* **New suite:** declare `PlannedRun`s in a thin script and call
  `experiments.run_suite`.

## Result schema

`run_config.json` carries `result_schema_version`:

| Version | Change |
|---|---|
| 2 | Validation-only per-round history; single final test evaluation. |
| 3 | Adds `adapter_method` and LoRA/rank keys, `communication_protocol`, model description by method; `train_rounds.csv` gains `adapter_method` and communication columns; dynamic runs add `rank_schedule.csv`. |

Version-2 hybrid-CNN runs and version-3 runs with `adapter-method = none`
use the same model, data and training, so they are comparable. Version 3 only
adds columns.
