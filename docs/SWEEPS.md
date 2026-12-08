# Automated sweeps and the agent hierarchy

This page covers how experiment campaigns run without a human in the loop,
and who decides what. It has three parts:

1. A comparison of workflows and the reason for the one chosen.
2. The sweep engine and spec format.
3. The subagent hierarchy and its decision rights.

## 1. Workflow comparison

We considered five ways of running a campaign such as C1, which consists of a
regime search, then confirmation, then a noise sweep. Scores are 1–5, where 5
is best. The scores are the project's judgement.

| Workflow | Autonomy | Reproducibility of decisions | Researcher degrees of freedom (5 = fewest) | Compute efficiency | Auditability | Fit for a thesis claim |
|---|---|---|---|---|---|---|
| **A. Manual:** a person runs cells and chooses the next step | 1 | 2 | 1 | 3 | 2 | Weak: choices are made after seeing results |
| **B. Fixed full grid:** one script runs everything | 4 | 5 | 4 | 1 | 4 | Good, but wasteful; no gating on whether the setup is meaningful |
| **C. Pre-registered staged engine (chosen):** code applies declared rules | 5 | 5 | 5 | 4 | 5 | Strong: every decision is replayable from the spec plus the run files |
| **D. LLM-agent adaptive loop:** an agent reads results and picks the next runs | 5 | 1 | 1 | 4 | 2 | Weak: decisions are non-deterministic and hard to pre-register; "garden of forking paths" |
| **E. Bayesian HPO / ASHA (for example Optuna)** | 5 | 3 | 3 | 5 | 3 | Fine for tuning nuisance hyperparameters on validation data; not for the hypothesis comparisons themselves |

**Decision.** Use C for every campaign that feeds a claim.

- Agents (§3) work *around* the engine. They design specs, gate them, operate
  the engine, and interpret the outputs. They never make in-sweep decisions.
- E remains an option later for a declared nuisance-tuning stage, with
  validation-only objectives and a fixed trial budget written in the spec.
- D is rejected for anything that feeds a claim. It is fine for exploratory
  brainstorming, which then becomes a new pre-registered spec.

**Why not let an agent decide adaptively?** Three reasons:

- The same results could lead an agent to different choices on different
  days, so the selection is not replayable.
- Every adaptive choice is a hidden comparison that inflates false
  discoveries.
- `docs/RESEARCH_STANDARDS.md` requires decisions to be fixed before running.

The engine makes decisions deterministic and logged
(`results/sweeps/<id>/decisions.json`), and they can be recomputed from the
run outputs.

## 2. The sweep engine

| Piece | Location |
|---|---|
| Engine | `src/lightdp_fl/sweep.py` |
| Entry point | `scripts/run_sweep.py` |
| Specs | `configs/sweeps/*.toml` |
| In-process launcher | `python -m lightdp_fl.simulate`, for machines that block the `flwr` executables |

```powershell
python scripts/run_sweep.py --spec configs/sweeps/c1_dp_rank.toml --dry-run
```

```powershell
python scripts/run_sweep.py --spec configs/sweeps/c1_dp_rank.toml --backend simulation --device cpu --set cache-dir=D:/lightdp_cache
```

```powershell
python scripts/run_sweep.py --spec configs/sweeps/c1_dp_rank.toml --backend flwr --gpu
```

### Spec format

- **`[sweep]`:**
  - `id`, `protocol`, `rounds`, `retries` (each failed cell is retried with a
    `_retryN` tag).
  - `[sweep.base]` holds run-config values shared by every cell.
- **`[[stage]]` (repeatable):**
  - `name` and `seeds`.
  - `variants`: a list of override tables.
  - `[stage.grid]`: lists of values. A list item may be a table that bundles
    keys, for example `{method = "smpc_dp", epsilon = 1e4}`. Each stage runs
    variants × grid × seeds.
  - `kind = "grid"` with `[stage.select]` picks the grid group (one grid
    combination) that maximizes the mean treatment − control gap over seeds.
    A group is eligible if its gap is at least `min-gap`. Gaps within
    `tie-tolerance` of the best count as ties, and the lower `cost` wins
    (the product of the listed keys).
  - `kind = "confirm"` with `from = "<stage>"` reruns the selected group's
    treatment and control on fresh seeds. It passes if the gap is at least
    `min-gap` for every seed (`require = "all"`) or on average
    (`require = "mean"`).
  - `from = "<stage>"` inherits the selected group's values, and
    `requires = [...]` gates on upstream decisions. If a gate fails, the stage
    is skipped and the decision log says why.
- **Metric:** `select.metric` must be a validation metric. The engine raises
  an error for anything else, so the test split cannot drive a decision.

### Engine behaviour

- **Reuse.** Before running a cell, the engine looks for a verified completed
  run whose computation-defining configuration is identical. Operational keys
  are ignored: tag, output and cache paths, device, round timeout. Which runs
  qualify depends on `[sweep] reuse`:
  - **`sweep` (default):** only runs from the same sweep run id. Rerunning
    the same command therefore resumes the sweep, and earlier manual or
    inspected runs can never enter a decision.
  - **`code`:** any run whose recorded `code_sha256` equals the current
    package source hash. Use it only for runs nobody has inspected.
- **Failures.** A cell that fails after its retries, or is stopped by
  `--max-runs`, makes its stage `incomplete`. Dependent stages are skipped.
  The engine never selects among the survivors of a partially failed stage.
- **Verification.** Every run must pass `verify_completed_run`: all rounds
  logged, no client failures, and exactly one test evaluation. Otherwise it
  counts as failed.
- **Outputs.** Written to `results/sweeps/<sweep-run-id>/`:

  | File | Contents |
  |---|---|
  | `spec.toml` | Frozen copy of the spec |
  | `manifest.json` | Sweep metadata |
  | `decisions.json` | Every decision with its inputs |
  | `cells.csv` | One row per cell: status, tag, run directory, metrics |
  | `report.md` | Readable report |

  Individual runs stay under `results/experiments/<machine-id>/<tag>/` as
  before.
- **Budget.** `--max-runs N` caps new launches.

## 3. Subagent hierarchy and decision rights

Project subagents are defined in `.claude/agents/`.

```
User (research questions, claims, approvals)
└── Orchestrator: the main Claude session
    ├── literature-scout     novelty and related work          (proposes)
    ├── sweep-designer       spec + protocol                   (proposes)
    ├── integrity-auditor    gate on specs and on write-ups    (veto: APPROVE/BLOCK)
    ├── sweep-operator       runs, resumes, diagnoses          (executes; no edits)
    └── results-analyst      interprets outputs, drafts results (proposes)
            ▲
            └── sweep engine (code): the only in-sweep decision maker
```

| Decision | Who decides | Who can block | Escalation |
|---|---|---|---|
| Research question; which contribution to pursue | User | — | — |
| Novelty verdict | literature-scout proposes, orchestrator accepts | integrity-auditor | User |
| Sweep design and thresholds | sweep-designer proposes, orchestrator adopts | integrity-auditor (BLOCK before launch) | User |
| Which cell, regime or gate passes during a sweep | **Engine, by the pre-registered rule** | Nobody; change it only through a new `_vN` spec | — |
| Retrying or diagnosing failed runs | sweep-operator, within `retries` | — | Orchestrator if more than `retries` |
| Interpretation and wording of results | results-analyst drafts | integrity-auditor (BLOCK before it reaches the user) | User |
| Publishing, committing or pushing | User | — | — |

**Standard loop:**

1. literature-scout checks novelty.
2. sweep-designer writes the spec and protocol.
3. integrity-auditor reviews the spec. Only after an APPROVE does
   sweep-operator dry-run and launch.
4. The engine decides within the sweep.
5. results-analyst drafts the results.
6. integrity-auditor reviews the draft. After an APPROVE, the orchestrator
   reports to the user.

Agents run on different model tiers by role. Judgement-heavy roles (design
and audit) use the strongest model. Operational and analysis roles use a
cheaper one.

## Limits

- The engine runs cells sequentially on one machine. Running cells in
  parallel across lab machines is future work. Run separate specs, or split
  the seeds, per machine.
- The selection rule supports one treatment/control contrast per stage. More
  complex decision rules (multi-objective, Pareto) need an engine change and
  tests.
- Under `reuse = "sweep"`, resuming after a code change mixes runs from
  before and after the change. `cells.csv` records `git_revision` for each
  run, and each run's `run_config.json` records `code_sha256`. Start a new
  sweep run id when the change can affect results.
