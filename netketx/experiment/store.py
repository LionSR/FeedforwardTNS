"""Runs on disk: one directory per experiment, named by what defines it.

::

    runs/<ansatz>-<problem>-<objective>-<hash>/
        experiment.json   the configuration (steps = the latest target)
        history.log       NetKet JsonLog of every step
        checkpoints/      Orbax checkpoints of driver, optimizer and state
        evaluation.json   measurements of the checkpoint with many samples

The hash covers every field but ``steps``, so asking for more steps of the same
experiment continues it, and any other change starts a new run.
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import msgspec
import orbax.checkpoint as ocp
import pandas as pd
from netket.experimental.checkpoint import AbstractCheckpointer, Checkpoint

from .config import digest, dump, load
from .spec import Experiment

ROOT = Path("runs")


@dataclass(frozen=True)
class Run:
    path: Path

    @classmethod
    def of(cls, experiment: Experiment, root: Path = ROOT) -> Run:
        kinds = (experiment.ansatz, experiment.problem, experiment.objective)
        slug = "-".join(type(kind).__name__ for kind in kinds)
        return cls(Path(root).absolute() / f"{slug}-{digest(experiment.identity)}")

    @classmethod
    def find(cls, ref: str | Path, root: Path = ROOT) -> Run:
        """A run by directory, directory name or hash."""
        if (path := Path(ref)).is_dir():
            return cls(path.absolute())
        matches = [run for run in runs(root) if run.path.name.endswith(str(ref))]
        if len(matches) != 1:
            raise LookupError(f"{len(matches)} runs in {root} match {str(ref)!r}.")
        return matches[0]

    @property
    def id(self) -> str:
        return self.path.name.rsplit("-", 1)[-1]

    @property
    def experiment(self) -> Experiment:
        return load(self.path / "experiment.json", Experiment)

    def record(self, experiment: Experiment):
        """Write the configuration, refusing one that belongs to another run."""
        if Run.of(experiment, self.path.parent) != self:
            raise ValueError(f"{experiment} is not the experiment of {self.path}.")
        self.path.mkdir(parents=True, exist_ok=True)
        dump(self.path / "experiment.json", experiment)

    def checkpointer(self, every: int = 50) -> OrbaxCheckpointer:
        return OrbaxCheckpointer(self.path / "checkpoints", every=every)

    @property
    def step(self) -> int:
        with self.checkpointer() as checkpointer:
            return checkpointer.latest_step() or 0

    @property
    def history(self) -> dict:
        path = self.path / "history.log"
        return json.loads(path.read_text()) if path.exists() else {}

    @property
    def evaluation(self) -> dict:
        path = self.path / "evaluation.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def variables(self):
        """The model variables of the latest checkpoint."""
        with self.checkpointer() as checkpointer:
            checkpoint = checkpointer.read()
        if checkpoint is None:
            raise FileNotFoundError(f"{self.path} has no checkpoint yet.")
        return checkpoint.state["variational_state"]["variables"]


def runs(root: Path = ROOT) -> Iterator[Run]:
    for path in sorted(Path(root).absolute().glob("*/experiment.json")):
        yield Run(path.parent)


def table(selection: Iterable[Run] | None = None) -> pd.DataFrame:
    """One row per run: its flattened configuration, step and evaluated means."""
    rows = []
    for run in runs() if selection is None else selection:
        evaluated = run.evaluation.get("values", {})
        rows.append(
            {"run": run.id, "step": run.step}
            | msgspec.to_builtins(run.experiment)
            | {key: stats["Mean"] for key, stats in evaluated.items()}
        )
    return pd.json_normalize(rows)


class OrbaxCheckpointer(AbstractCheckpointer):
    """NetKet's checkpointer interface on an Orbax ``CheckpointManager``."""

    def __init__(self, directory: Path, every: int = 50):
        self.manager = ocp.CheckpointManager(
            Path(directory).absolute(),
            options=ocp.CheckpointManagerOptions(
                save_interval_steps=every, max_to_keep=2
            ),
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def latest_step(self) -> int | None:
        return self.manager.latest_step()

    def read(self, step=None, *, target=None) -> Checkpoint | None:
        if (step := self.latest_step() if step is None else step) is None:
            return None
        state = self.manager.restore(step, args=ocp.args.StandardRestore(target))
        return Checkpoint(step, state, {})

    def restore(self, driver, *, start_step, target_step):
        checkpoint = self.read()
        return None if checkpoint is None else checkpoint.state

    def should_save(self, step, *, last):
        return last or self.manager.should_save(step)

    def save(self, step, state):
        self.manager.save(step, args=ocp.args.StandardSave(state), force=True)

    def wait(self):
        self.manager.wait_until_finished()

    def close(self, cause=None):
        self.manager.close()
