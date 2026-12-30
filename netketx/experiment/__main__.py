"""``python -m netketx.experiment {train,evaluate,runs}``.

Train takes an experiment from flags, from a TOML/JSON file, or from a file
with flags overriding it::

    python -m netketx.experiment train problem:heisenberg --problem.L 4 \\
        ansatz:mpdo --ansatz.bond-dim 8 objective:renyi --objective.beta 0.4
    python -m netketx.experiment train sweep.toml --steps 1000
"""

import sys
from pathlib import Path
from typing import Annotated

import tyro

from .config import load
from .spec import Experiment, Resources
from .store import ROOT, Run, runs
from .vmc import IN_CHUNKS, evaluate, train


def main(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv
    default = Experiment()
    match argv:
        case ["train", file, *rest] if Path(file).suffix in {".toml", ".json"}:
            default, argv = load(file, Experiment), ["train", *rest]

    def train_(
        experiment: Annotated[Experiment, tyro.conf.arg(name="")] = default,
        root: Path = ROOT,
        resources: Resources = Resources(),
    ):
        """Train an experiment to its step count, resuming its run if one exists.

        A leading TOML or JSON file sets the defaults that flags override.
        """
        print(train(experiment, root=root, resources=resources).path)

    def evaluate_(
        run: str,
        /,
        samples: int = 65536,
        diagonal_samples: int = 65536,
        root: Path = ROOT,
        resources: Resources = IN_CHUNKS,
    ):
        """Measure a run's checkpoint, given by directory or hash, with more samples."""
        result = evaluate(
            Run.find(run, root),
            samples=samples,
            diagonal_samples=diagonal_samples,
            resources=resources,
        )
        for key, stats in result["values"].items():
            print(f"{key:>16} {stats['Mean']: .8f} ± {stats['Sigma']:.1e}")

    def runs_(root: Path = ROOT):
        """One line per run: hash, checkpoint step, ansatz, problem and objective."""
        for run in runs(root):
            e = run.experiment
            print(
                f"{run.id}  {run.step:>6}/{e.steps:<6} {e.ansatz}  {e.problem}  {e.objective}"
            )

    tyro.extras.subcommand_cli_from_dict(
        {"train": train_, "evaluate": evaluate_, "runs": runs_},
        prog="python -m netketx.experiment",
        args=argv,
        config=(tyro.conf.CascadeSubcommandArgs,),
    )


if __name__ == "__main__":
    main()
