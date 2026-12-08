# Flower FedAvg, privacy extensions, and Dynamic FFA-LoRA

This repository contains Flower applications for CIFAR-10 federated learning.
The maintained implementation is in `src/lightdp_fl/`; archived notebooks and
results are historical research records.

**Thesis direction.** The project builds on FedAvg (McMahan et al., 2017) and
LoRA (Hu et al., 2022). Its base paper is FFA-LoRA (Sun et al., ICLR 2024),
and it proposes **Dynamic FFA-LoRA**: a server-side rank schedule inside
FFA-LoRA's frozen-`A` framework, motivated by the dynamic-rank idea of
Fed-DLoRA (Li et al., 2026). All three adapter methods are implemented on a
LoRA-adapted ResNet-18 layer4 and evaluated on convergence speed,
communication cost and accuracy. Experiments are planned but not yet run; see
the [method specification](docs/DYNAMIC_FFA_LORA.md) and the
[study protocol](docs/protocols/2026-12_dynamic_ffa_lora.md).

The training baseline now follows the standard federated-averaging workflow:
Flower coordinates client rounds, each client trains locally for configured
epochs, and the server aggregates client model weights weighted by local
example counts. The project also retains per-example clipped local training
and client-update privacy methods as separately named research extensions.
This is a research-aligned baseline and experiment framework, not a claim that
the model or privacy mechanisms are state of the art.

## Clone and run

On Linux or macOS:

```bash
git clone https://github.com/AbdullahRafi123/team21Cse4610DesignProject.git
cd team21Cse4610DesignProject
bash setup/initialize.sh
source "$HOME/.venvs/lightdp-flower-project/bin/activate"
flwr run . --stream
```

On Windows, clone the repository and run `launchers\run_windows.bat` from the
clone. The launcher installs the environment if needed and starts the smoke
run.

The default run is a small, two-round, five-client Flower simulation. The
initializer installs the project in a virtual environment outside the clone;
the first run may download CIFAR-10 and pretrained ResNet-18 weights. On Linux
run `./launchers/run_linux.sh`; on macOS run `./launchers/run_macos.command` to
initialize and launch directly.
For all setup options and machine deployment, see the [run guide](docs/USAGE.md).

Completed runs receive a unique UTC, machine-labelled tag and are written to
`results/experiments/<machine-id>/<tag>/`. The canonical run records are staged
with `git add` automatically after completion. This does not create a commit;
review the staged files and commit them when ready.

## Start here

- [Software architecture](docs/ARCHITECTURE.md): repository layout, package
  map, the per-round data flow, tested invariants, and how to extend it.
- [Dynamic FFA-LoRA specification](docs/DYNAMIC_FFA_LORA.md): LoRA, FFA-LoRA,
  and the proposed rank schedule; communication arithmetic; evaluation plan.
- [Configuration reference](docs/CONFIGURATION.md): every run-config key.
- [Automated sweeps and agent hierarchy](docs/SWEEPS.md): pre-registered staged
  sweeps (`scripts/run_sweep.py`), a workflow comparison, and the project subagents
  in `.claude/agents/` with their decision rights.
- [Research gaps and contribution portfolio](docs/research/2026-12-08_research_gaps_and_contributions.md):
  literature map, firm gaps, candidate contributions C1–C5, and an RTX 3090
  compute plan (proposal; no measured results).
- [Second-wave gap screen](docs/research/2026-12-08_second_wave_gaps.md):
  15 low-hanging candidates scored; shortlist W1–W6 (linear-probe control,
  head/adapter clipping split, `A`-seed variance); proposal only.
- [References](docs/REFERENCES.md): methods, data, weights, and frameworks.
- [Installation and run guide](docs/USAGE.md): clone, setup, smoke runs, GPU
  runs, experiment scripts, result locations, and resuming.
- [Current experiment analysis](docs/analysis/2026-10-10_fedavg_privacy_comparison.md): the
  completed October 2026 comparison, its limitations, and the recommended
  follow-up.
- [Research standards](docs/RESEARCH_STANDARDS.md): protocol, reproducibility,
  reporting, privacy, and release requirements.
- [Experiment protocol template](docs/protocols/TEMPLATE.md): fill
  this out before confirmatory runs. The draft adapter study is
  [protocols/2026-12_dynamic_ffa_lora.md](docs/protocols/2026-12_dynamic_ffa_lora.md).
- [Federated method definitions](docs/FEDERATED_METHODS.md): standard FedAvg,
  retained clipped local-SGD and privacy extensions, partitions, evaluation,
  and runtime tuning.
- [Multi-machine deployment guide](docs/USAGE.md#multi-machine-flower-deployment):
  SuperLink/SuperNode setup and client-local training data.
- [Ten-client same-host Flower lab](docs/TEN_CLIENT_LAB.md): non-interactive
  ten-client networked runs, all maintained method variants, continuation, and
  diagnostic records.
- [Results index](results/experiments/README.md): active run artifacts and
  provenance expectations.

## Research scope

The active application uses CIFAR-10 and torchvision ResNet-18 features
(global-pooled features for the hybrid CNN; layer3 activations feeding a
LoRA-adapted layer4 for the adapter methods). Communication figures are
float32 array payloads and exclude transport overhead. The
`lightdp` method simulates pairwise masks using matching seeds; it is not
production cryptography or a key-exchange implementation. `smpc_dp` is an
idealized secure-aggregation baseline, not a cryptographic transport. Privacy,
security, and reconstruction claims must stay within the implementation and
documented threat model. The networked Flower runtime transports client
updates, but Flower deployment alone does not provide secure aggregation or
differential privacy.

Archived notebook outputs are not independent replications of the maintained
Flower application. A smoke run verifies that the software starts and writes
records; it does not establish research findings. The October 2026 comparison
is exploratory and has unresolved evaluation and provenance limitations; see
its analysis before interpreting the numbers.

## Citation and licensing

See [CITATION.cff](CITATION.cff) for software metadata and
[docs/REFERENCES.md](docs/REFERENCES.md) for what to cite: CIFAR-10, the exact
torchvision ResNet-18 weight variant, Flower, ResNet, FedAvg, LoRA, FFA-LoRA,
Fed-DLoRA, and other borrowed methods or code. Confirm dataset and pretrained-weight terms before
redistributing artifacts. The repository source is MIT licensed; third-party
assets retain their own terms.
