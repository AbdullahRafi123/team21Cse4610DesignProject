"""Staged, pre-registered experiment sweeps that run without human intervention.

A sweep spec (``configs/sweeps/*.toml``) declares every run *and every
decision rule* before anything executes. The engine then:

1. expands each stage into cells (variants × grid × seeds);
2. reuses a completed run with an identical configuration only if the reuse
   policy allows it. Under ``sweep`` (the default) that means a run from this
   same sweep run, i.e. resume. Under ``code`` it means a run whose recorded
   ``code_sha256`` equals the current package. Otherwise the engine runs the
   cell and verifies its provenance files. A failed cell makes its stage
   ``incomplete``, which blocks every dependent stage;
3. applies the stage's declared selection or confirmation rule, using
   **validation metrics only**. The engine refuses any other metric, so the test
   split never influences a decision;
4. gates later stages on earlier decisions, and writes a manifest, the decision
   log and a report under ``results/sweeps/<sweep-run-id>/``.

Decisions are made by this code, not by a person or an agent, so the same spec
and the same run outputs always give the same decisions. Agents and people
write specs and interpret reports (docs/SWEEPS.md).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Mapping

try:  # Python >= 3.11
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from .config import RunConfig, run_config_from_metadata
from .flower_cli import serialize_run_config

# Keys that do not change what is computed, so they are ignored when matching
# a cell against an existing completed run.
OPERATIONAL_KEYS = frozenset({
    "tag", "output_dir", "cache_dir", "device", "git_track_results", "round_timeout", "resume",
})
SELECTION_METRICS = frozenset({"selected_validation_accuracy", "best_validation_accuracy",
                               "final_validation_accuracy"})
STAGE_KINDS = ("grid", "confirm")
REUSE_POLICIES = ("sweep", "code")


# --------------------------------------------------------------------- spec
@dataclass(frozen=True)
class SelectRule:
    metric: str
    treatment: dict[str, Any]
    control: dict[str, Any]
    min_gap: float
    tie_tolerance: float = 0.0
    cost: tuple[str, ...] = ()
    require: str = "all"  # confirm stages: "all" seeds or the "mean" gap

    def __post_init__(self) -> None:
        if self.metric not in SELECTION_METRICS:
            raise ValueError(
                f"Selection metric must be a validation metric {sorted(SELECTION_METRICS)}; "
                f"got {self.metric!r}. The test split may not drive decisions."
            )
        if self.require not in ("all", "mean"):
            raise ValueError("select.require must be 'all' or 'mean'")
        if not self.treatment or not self.control:
            raise ValueError("select needs non-empty treatment and control filters")


@dataclass(frozen=True)
class StageSpec:
    name: str
    kind: str
    seeds: tuple[int, ...]
    variants: tuple[dict[str, Any], ...] = ({},)
    grid: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    inherit: str | None = None
    requires: tuple[str, ...] = ()
    select: SelectRule | None = None


@dataclass(frozen=True)
class SweepSpec:
    id: str
    description: str
    protocol: str
    rounds: int
    retries: int
    base: dict[str, Any]
    stages: tuple[StageSpec, ...]
    reuse: str = "sweep"


def load_spec(path: Path) -> SweepSpec:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    sweep = raw.get("sweep", {})
    stages: list[StageSpec] = []
    names: set[str] = set()
    for entry in raw.get("stage", []):
        name = str(entry["name"])
        if not re.fullmatch(r"[a-z0-9_]+", name) or name in names:
            raise ValueError(f"Stage names must be unique snake_case; got {name!r}")
        kind = str(entry.get("kind", "grid"))
        if kind not in STAGE_KINDS:
            raise ValueError(f"Stage {name}: kind must be one of {STAGE_KINDS}")
        inherit = entry.get("from")
        requires = tuple(entry.get("requires", []))
        for dependency in ([inherit] if inherit else []) + list(requires):
            if dependency not in names:
                raise ValueError(f"Stage {name} depends on unknown or later stage {dependency!r}")
        select = None
        if "select" in entry:
            s = entry["select"]
            select = SelectRule(
                metric=str(s.get("metric", "selected_validation_accuracy")),
                treatment=dict(s.get("treatment", {})),
                control=dict(s.get("control", {})),
                min_gap=float(s.get("min-gap", 0.0)),
                tie_tolerance=float(s.get("tie-tolerance", 0.0)),
                cost=tuple(s.get("cost", [])),
                require=str(s.get("require", "all")),
            )
        if kind == "confirm" and (select is None or not inherit):
            raise ValueError(f"Confirm stage {name} needs 'from' and a select rule")
        if inherit and kind == "grid":
            source = next(stage for stage in stages if stage.name == inherit)
            if source.select is None:
                raise ValueError(f"Stage {name} inherits from {inherit}, which selects nothing")
        seeds = tuple(int(seed) for seed in entry.get("seeds", []))
        if not seeds:
            raise ValueError(f"Stage {name} needs at least one seed")
        stages.append(StageSpec(
            name=name, kind=kind, seeds=seeds,
            variants=tuple(dict(v) for v in entry.get("variants", [{}])) or ({},),
            grid={key: tuple(values) for key, values in entry.get("grid", {}).items()},
            inherit=inherit, requires=requires, select=select,
        ))
        names.add(name)
    if not stages:
        raise ValueError("A sweep needs at least one [[stage]]")
    spec = SweepSpec(
        id=str(sweep["id"]),
        description=str(sweep.get("description", "")),
        protocol=str(sweep.get("protocol", "")),
        rounds=int(sweep["rounds"]),
        retries=int(sweep.get("retries", 1)),
        base=dict(sweep.get("base", {})),
        stages=tuple(stages),
        reuse=str(sweep.get("reuse", "sweep")),
    )
    if spec.reuse not in REUSE_POLICIES:
        raise ValueError(f"sweep.reuse must be one of {REUSE_POLICIES}")
    if spec.rounds <= 0 or spec.retries < 0:
        raise ValueError("sweep.rounds must be > 0 and sweep.retries >= 0")
    return spec


# -------------------------------------------------------------------- cells
@dataclass(frozen=True)
class Cell:
    stage: str
    slug: str
    seed: int
    overrides: dict[str, Any]   # kebab-case run-config values, excluding tag/output

    def tag(self, sweep_run_id: str, attempt: int = 0) -> str:
        suffix = f"_retry{attempt}" if attempt else ""
        return f"{sweep_run_id}_{self.stage}_{self.slug}_s{self.seed}{suffix}"


def _flatten(values: Mapping[str, Any]) -> dict[str, Any]:
    """Merge grid values that are tables (bundles of keys) into one mapping."""
    out: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, Mapping):
            out.update(value)
        else:
            out[key] = value
    return out


def _slug(values: Mapping[str, Any]) -> str:
    parts = []
    for key, value in values.items():
        short = "".join(word[0] for word in key.split("-"))
        text = str(value).lower()
        parts.append(text if isinstance(value, str) else f"{short}{text}")
    slug = "-".join(parts) or "base"
    return re.sub(r"[^a-z0-9_.-]+", "", slug.replace("_", ""))[:96]


def expand_stage(stage: StageSpec, inherited: Mapping[str, Any]) -> list[Cell]:
    keys = list(stage.grid)
    combos = itertools.product(*(stage.grid[key] for key in keys)) if keys else [()]
    cells = []
    for combo in combos:
        grid_values = _flatten(dict(zip(keys, combo)))
        for variant in stage.variants:
            varying = {**variant, **grid_values}
            for seed in stage.seeds:
                overrides = {**inherited, **varying, "seed": seed}
                cells.append(Cell(stage.name, _slug(varying), seed, overrides))
    tags = [(cell.slug, cell.seed) for cell in cells]
    if len(set(tags)) != len(tags):
        raise ValueError(f"Stage {stage.name} produces duplicate cells; make variants distinct")
    return cells


def matches(values: Mapping[str, Any], selector: Mapping[str, Any]) -> bool:
    return all(values.get(key) == value for key, value in selector.items())


# ------------------------------------------------------------ run records
def flower_defaults(project_root: Path) -> dict[str, Any]:
    raw = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    return dict(raw["tool"]["flwr"]["app"]["config"])


def normalized_config(run_config: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict[str, Any]:
    """Return the computation-defining configuration of a run (snake_case)."""
    cfg = RunConfig.from_mapping({**defaults, **run_config})
    return {key: value for key, value in cfg.snapshot().items() if key not in OPERATIONAL_KEYS}


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_metrics(run_dir: Path) -> dict[str, Any]:
    """Read decision and report metrics from a verified run directory."""
    final = json.loads((run_dir / "final_metrics.json").read_text(encoding="utf-8"))
    history = _read_csv(run_dir / "history.csv")
    accuracy_key = next((k for k in (history[0] if history else {}) if k.endswith("val_accuracy")),
                        None)
    validation = [float(row[accuracy_key]) for row in history
                  if accuracy_key and row.get(accuracy_key) not in (None, "")]
    train = _read_csv(run_dir / "train_rounds.csv")
    ranks = [int(row["rank_trainable_total"]) for row in train if row.get("rank_trainable_total")]
    saved = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    return {
        "git_revision": saved.get("git_revision"),
        "code_sha256": saved.get("code_sha256"),
        "git_worktree_dirty": saved.get("git_worktree_dirty"),
        "selected_validation_accuracy": float(final.get("selected_validation_accuracy", math.nan)),
        "selected_validation_round": final.get("selected_validation_round"),
        "best_validation_accuracy": max(validation) if validation else math.nan,
        "final_validation_accuracy": validation[-1] if validation else math.nan,
        "test_accuracy": float(final.get("test_accuracy", math.nan)),
        "cumulative_uplink_bytes": int(float(train[-1]["cumulative_uplink_bytes"])) if train else 0,
        "mean_trainable_rank": sum(ranks) / len(ranks) if ranks else None,
    }


def find_completed_run(
    target: Mapping[str, Any],
    runs_root: Path,
    defaults: Mapping[str, Any],
    verify: Callable[[str, int], Path],
    eligible: Callable[[Mapping[str, Any]], bool] = lambda saved: True,
) -> Path | None:
    """Return a verified completed run whose configuration equals ``target``.

    ``eligible`` filters candidate ``run_config.json`` records first (the
    sweep's reuse policy).
    """
    for config_path in sorted(runs_root.glob("*/*/run_config.json")):
        try:
            saved = json.loads(config_path.read_text(encoding="utf-8"))
            if not eligible(saved):
                continue
            candidate = normalized_config(run_config_from_metadata(saved), defaults)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        if candidate != target:
            continue
        try:
            return verify(str(saved["tag"]), int(saved["num_server_rounds"]))
        except (OSError, RuntimeError, ValueError, KeyError):
            continue
    return None


# --------------------------------------------------------------- backends
def simulation_backend(project_root: Path, num_cpus: float, num_gpus: float,
                       log: Callable[[str], None]) -> Callable[[dict[str, Any]], int]:
    """Run each cell in a fresh process through Flower's simulation engine."""
    def run(values: dict[str, Any]) -> int:
        backend = json.dumps({"client_resources": {"num_cpus": num_cpus, "num_gpus": num_gpus}})
        command = [
            sys.executable, "-m", "lightdp_fl.simulate", "--app", str(project_root),
            "--num-supernodes", str(values["num-clients"]),
            "--run-config", serialize_run_config(values), "--backend-config", backend,
        ]
        log(f"exec: {' '.join(command[:6])} ... tag={values['tag']}")
        return subprocess.call(command, cwd=project_root)
    return run


def flwr_backend(project_root: Path, gpu: bool, gpu_fraction: str
                 ) -> Callable[[dict[str, Any]], int]:
    """Run each cell with the ``flwr`` CLI and the project's federation profiles."""
    from .experiments import simulation_federation
    from .flower_cli import run_flower_app

    def run(values: dict[str, Any]) -> int:
        federation = simulation_federation(int(values["num-clients"]), gpu, gpu_fraction)
        result = run_flower_app(federation, run_config=serialize_run_config(values),
                                cwd=project_root, check=False)
        return result.returncode
    return run


# ----------------------------------------------------------------- engine
@dataclass
class CellResult:
    cell: Cell
    status: str                   # completed | reused | failed | planned
    run_dir: str | None = None
    tag: str | None = None
    attempts: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)


class SweepEngine:
    def __init__(
        self,
        spec: SweepSpec,
        spec_path: Path,
        project_root: Path,
        sweep_run_id: str,
        runner: Callable[[dict[str, Any]], int] | None,
        *,
        device: str = "auto",
        dry_run: bool = False,
        max_runs: int | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.spec = spec
        self.spec_path = spec_path
        self.root = project_root
        self.sweep_run_id = sweep_run_id
        self.runner = runner
        self.device = device
        self.dry_run = dry_run
        self.max_runs = max_runs
        self.log = log
        self.defaults = flower_defaults(project_root)
        self.out = project_root / "results" / "sweeps" / sweep_run_id
        self.runs_root = project_root / "results" / "experiments"
        self.results: dict[str, list[CellResult]] = {}
        from .run_tracking import code_fingerprint
        self.code_sha256 = code_fingerprint()
        self.decisions: dict[str, dict[str, Any]] = {}
        self.executed = 0

    # -- helpers
    def _values(self, cell: Cell, tag: str) -> dict[str, Any]:
        return {
            **self.spec.base, **cell.overrides,
            "num-server-rounds": self.spec.rounds, "tag": tag, "device": self.device,
            "git-track-results": False,
        }

    def _reusable(self, saved: Mapping[str, Any]) -> bool:
        if self.spec.reuse == "code":
            return saved.get("code_sha256") == self.code_sha256
        return str(saved.get("tag", "")).startswith(f"{self.sweep_run_id}_")

    def _verify(self, tag: str, rounds: int) -> Path:
        from .experiments import verify_completed_run
        return verify_completed_run(tag, rounds, self.root)

    def _execute(self, cell: Cell) -> CellResult:
        target = normalized_config(self._values(cell, "x"), self.defaults)
        existing = find_completed_run(target, self.runs_root, self.defaults, self._verify,
                                      self._reusable)
        if existing is not None:
            metrics = run_metrics(existing)
            if self.spec.reuse == "sweep" and metrics.get("code_sha256") != self.code_sha256:
                raise RuntimeError(
                    f"Refusing to resume: {existing.name} was produced by different code "
                    f"(code_sha256 {metrics.get('code_sha256')} != {self.code_sha256}). "
                    "Start a new --sweep-run-id after a code change."
                )
            self.log(f"[reuse] {cell.stage}/{cell.slug}/s{cell.seed} <- {existing.name}")
            return CellResult(cell, "reused", str(existing), existing.name, 0, metrics)
        if self.dry_run:
            return CellResult(cell, "planned", tag=cell.tag(self.sweep_run_id))
        for attempt in range(self.spec.retries + 1):
            if self.max_runs is not None and self.executed >= self.max_runs:
                self.log(f"[budget] max-runs={self.max_runs} reached; not running {cell.slug}")
                return CellResult(cell, "failed", tag=None, attempts=attempt)
            tag = cell.tag(self.sweep_run_id, attempt)
            started = time.monotonic()
            self.log(f"[run] {tag} (attempt {attempt + 1}/{self.spec.retries + 1})")
            assert self.runner is not None
            code = self.runner(self._values(cell, tag))
            self.executed += 1
            try:
                run_dir = self._verify(tag, self.spec.rounds)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                self.log(f"[fail] {tag} exit={code} after {time.monotonic() - started:.0f}s: {exc}")
                continue
            self.log(f"[done] {tag} in {time.monotonic() - started:.0f}s")
            return CellResult(cell, "completed", str(run_dir), tag, attempt + 1, run_metrics(run_dir))
        return CellResult(cell, "failed", attempts=self.spec.retries + 1)

    # -- decisions
    def _gaps(self, results: list[CellResult], rule: SelectRule, group_keys: list[str]
              ) -> dict[tuple, dict[str, Any]]:
        groups: dict[tuple, dict[str, Any]] = {}
        for result in results:
            values = result.cell.overrides
            key = tuple((k, json.dumps(values.get(k), sort_keys=True)) for k in group_keys)
            group = groups.setdefault(key, {"values": {k: values.get(k) for k in group_keys},
                                            "treatment": {}, "control": {}})
            metric = result.metrics.get(rule.metric, math.nan)
            if result.status not in ("completed", "reused"):
                metric = math.nan
            if matches(values, rule.treatment):
                group["treatment"][result.cell.seed] = metric
            elif matches(values, rule.control):
                group["control"][result.cell.seed] = metric
        for group in groups.values():
            seeds = sorted(set(group["treatment"]) | set(group["control"]))
            gaps = [group["treatment"].get(s, math.nan) - group["control"].get(s, math.nan)
                    for s in seeds]
            group["gaps_by_seed"] = dict(zip(seeds, gaps))
            group["complete"] = bool(gaps) and all(math.isfinite(g) for g in gaps)
            group["mean_gap"] = sum(gaps) / len(gaps) if group["complete"] else math.nan
            cost = 1.0
            for name in rule.cost:
                value = group["values"].get(name)
                cost *= float(value) if isinstance(value, (int, float)) and value else 1.0
            group["cost"] = cost
        return groups

    def _decide_grid(self, stage: StageSpec, results: list[CellResult]) -> dict[str, Any]:
        rule = stage.select
        assert rule is not None
        group_keys = [k for k in _flatten({k: v[0] for k, v in stage.grid.items()})]
        groups = self._gaps(results, rule, group_keys)
        failed = [r.cell.tag(self.sweep_run_id) for r in results
                  if r.status not in ("completed", "reused")]
        eligible = [g for g in groups.values() if g["complete"] and g["mean_gap"] >= rule.min_gap]
        decision: dict[str, Any] = {
            "stage": stage.name, "kind": "select", "metric": rule.metric,
            "rule": (f"maximize mean({rule.treatment} - {rule.control}) over seeds; eligible if "
                     f">= {rule.min_gap}; ties within {rule.tie_tolerance} -> lowest cost "
                     f"{list(rule.cost)}"),
            "groups": [_jsonable(g) for g in groups.values()],
        }
        if failed:
            # Never select among the survivors of a partially failed stage.
            decision.update(status="incomplete", selected=None, failed_cells=failed)
            return decision
        if not eligible:
            decision.update(status="no_eligible_group", selected=None)
            return decision
        best = max(g["mean_gap"] for g in eligible)
        tied = [g for g in eligible if g["mean_gap"] >= best - rule.tie_tolerance]
        tied.sort(key=lambda g: (g["cost"], -g["mean_gap"], json.dumps(g["values"], sort_keys=True)))
        decision.update(status="selected", selected=tied[0]["values"],
                        selected_mean_gap=tied[0]["mean_gap"])
        return decision

    def _decide_confirm(self, stage: StageSpec, results: list[CellResult]) -> dict[str, Any]:
        rule = stage.select
        assert rule is not None
        groups = self._gaps(results, rule, [])
        group = next(iter(groups.values()), {"complete": False, "gaps_by_seed": {}, "mean_gap": math.nan})
        gaps = list(group["gaps_by_seed"].values())
        if not group["complete"]:
            return {"stage": stage.name, "kind": "confirm", "status": "incomplete",
                    "gaps_by_seed": group["gaps_by_seed"]}
        if rule.require == "all":
            passed = all(g >= rule.min_gap for g in gaps)
        else:
            passed = group["mean_gap"] >= rule.min_gap
        return {
            "stage": stage.name, "kind": "confirm", "metric": rule.metric,
            "rule": f"gap >= {rule.min_gap} for {rule.require} seeds",
            "gaps_by_seed": group["gaps_by_seed"], "mean_gap": group["mean_gap"],
            "status": "confirmed" if passed else "not_confirmed",
        }

    def _inherited(self, stage: StageSpec) -> dict[str, Any] | None:
        if not stage.inherit:
            return {}
        decision = self.decisions.get(stage.inherit, {})
        return dict(decision["selected"]) if decision.get("selected") else None

    def _blocked(self, stage: StageSpec) -> str | None:
        for name in ((stage.inherit,) if stage.inherit else ()) + stage.requires:
            status = self.decisions.get(name, {}).get("status")
            if self.dry_run and status == "planned":
                continue
            if status not in (None, "selected", "confirmed", "ran"):
                return f"{name}: {status}"
            if name not in self.decisions:
                return f"{name}: not run"
        return None

    # -- main loop
    def run(self) -> dict[str, Any]:
        self.out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.spec_path, self.out / "spec.toml")
        started = datetime.now(timezone.utc).isoformat()
        for stage in self.spec.stages:
            blocked = self._blocked(stage)
            if blocked:
                self.decisions[stage.name] = {"stage": stage.name, "status": "skipped",
                                              "reason": f"gate not met ({blocked})"}
                self.log(f"[skip] stage {stage.name}: {blocked}")
                self._write(started)
                continue
            inherited = self._inherited(stage)
            if inherited is None and self.dry_run:
                inherited = {}  # upstream selection unknown until it runs
            if inherited is None:
                self.decisions[stage.name] = {"stage": stage.name, "status": "skipped",
                                              "reason": "nothing selected upstream"}
                continue
            if stage.kind == "confirm":
                rule = stage.select
                assert rule is not None
                cells = [
                    Cell(stage.name, _slug(variant), seed, {**inherited, **variant, "seed": seed})
                    for variant in (rule.treatment, rule.control) for seed in stage.seeds
                ]
            else:
                cells = expand_stage(stage, inherited)
            self.log(f"[stage] {stage.name}: {len(cells)} cells, inherited={inherited}")
            results = []
            for cell in cells:
                results.append(self._execute(cell))
                self.results[stage.name] = results
                self._write(started)
            if self.dry_run and any(r.status == "planned" for r in results):
                self.decisions[stage.name] = {"stage": stage.name, "status": "planned"}
                continue
            if stage.select is None:
                ok = all(r.status in ("completed", "reused") for r in results)
                self.decisions[stage.name] = {"stage": stage.name,
                                              "status": "ran" if ok else "incomplete"}
            elif stage.kind == "confirm":
                self.decisions[stage.name] = self._decide_confirm(stage, results)
            else:
                self.decisions[stage.name] = self._decide_grid(stage, results)
            self.log(f"[decision] {stage.name}: {self.decisions[stage.name].get('status')} "
                     f"{self.decisions[stage.name].get('selected', '')}")
            self._write(started)
        self._write(started, finished=True)
        return self.decisions

    # -- outputs
    def _write(self, started: str, finished: bool = False) -> None:
        cells = []
        for stage_results in self.results.values():
            for r in stage_results:
                cells.append({
                    "stage": r.cell.stage, "slug": r.cell.slug, "seed": r.cell.seed,
                    "status": r.status, "tag": r.tag, "attempts": r.attempts,
                    "run_dir": r.run_dir, "overrides": json.dumps(r.cell.overrides, sort_keys=True),
                    **{k: v for k, v in r.metrics.items()},
                })
        manifest = {
            "sweep_id": self.spec.id, "sweep_run_id": self.sweep_run_id,
            "protocol": self.spec.protocol, "description": self.spec.description,
            "started_at_utc": started, "finished": finished, "dry_run": self.dry_run,
            "rounds": self.spec.rounds, "base": self.spec.base,
            "reuse_policy": self.spec.reuse, "engine_code_sha256": self.code_sha256,
            "decision_policy": "pre-registered rules in spec.toml; validation metrics only",
        }
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (self.out / "decisions.json").write_text(
            json.dumps(_jsonable(self.decisions), indent=2), encoding="utf-8")
        if cells:
            fieldnames: list[str] = []
            for row in cells:
                fieldnames.extend(k for k in row if k not in fieldnames)
            with (self.out / "cells.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
                writer.writeheader()
                writer.writerows(cells)
        (self.out / "report.md").write_text(self._report(cells, finished), encoding="utf-8")

    def _report(self, cells: list[dict[str, Any]], finished: bool) -> str:
        lines = [
            f"# Sweep report: {self.spec.id} ({self.sweep_run_id})", "",
            "*Generated by `lightdp_fl.sweep`. Decisions use validation metrics only and "
            "follow the pre-registered rules in `spec.toml`. Test accuracy is reported for "
            "completeness and never used for a decision. A `confirmed` gate is an "
            "engine status, not a confirmatory finding; results are exploratory unless "
            "the protocol's confirmatory criteria are met. Interpret within the protocol: "
            f"{self.spec.protocol or 'n/a'}.*", "",
            f"Status: {'finished' if finished else 'in progress'}", "",
        ]
        for stage in self.spec.stages:
            decision = self.decisions.get(stage.name, {})
            lines += [f"## Stage `{stage.name}` — {decision.get('status', 'pending')}", ""]
            if decision.get("rule"):
                lines += [f"Rule: {decision['rule']}", ""]
            if decision.get("selected"):
                lines += [f"Selected: `{json.dumps(decision['selected'])}` "
                          f"(mean gap {decision.get('selected_mean_gap', float('nan')):.2f})", ""]
            if decision.get("kind") == "confirm":
                lines += [f"Gaps by seed: {decision.get('gaps_by_seed')}", ""]
            if decision.get("reason"):
                lines += [f"Reason: {decision['reason']}", ""]
            rows = [c for c in cells if c["stage"] == stage.name]
            if rows:
                lines += ["| cell | seed | status | sel. val acc | test acc | uplink MB | mean trainable rank | run |",
                          "|---|---:|---|---:|---:|---:|---:|---|"]
                for c in rows:
                    def fmt(value: Any, scale: float = 1.0, digits: int = 2) -> str:
                        return "" if value in (None, "") or (isinstance(value, float) and math.isnan(value)) \
                            else f"{float(value) / scale:.{digits}f}"
                    lines.append(
                        f"| {c['slug']} | {c['seed']} | {c['status']} | "
                        f"{fmt(c.get('selected_validation_accuracy'))} | {fmt(c.get('test_accuracy'))} | "
                        f"{fmt(c.get('cumulative_uplink_bytes'), 1e6, 3)} | "
                        f"{fmt(c.get('mean_trainable_rank'))} | {c.get('tag') or ''} |")
                lines.append("")
        return "\n".join(lines) + "\n"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
