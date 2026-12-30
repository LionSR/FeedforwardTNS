"""Benchmarks of the netketx models: ``python -m examples.bench --help``."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import tyro
from tyro.conf import Positional

from .cases import CASES, select
from .compare import table

type Op = Literal["forward", "gradient", "jacobian"]


def _isolated(name: str, ops: tuple[Op, ...], options: list[str]):
    """One case in a child process: the allocator and its peaks start from zero."""
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "case.json"
        command = [sys.executable, "-m", "examples.bench", "models", *options]
        command += ["--only", name, "--ops", *ops, "--out", str(out)]
        child = subprocess.run(command, capture_output=True, text=True)
        if out.exists():
            data = json.loads(out.read_text())
            return data["meta"], data["results"][name]
    last = (child.stderr.strip().splitlines() or ["no output"])[-1]
    failure = dict(error=f"exit {child.returncode}: {last[:200]}")
    return None, dict.fromkeys(ops, failure)


def models(
    out: Path,
    cases: Literal["table", "sweep", "big"] = "table",
    only: tuple[str, ...] = (),
    skip: tuple[str, ...] = (),
    ops: tuple[Op, ...] = ("forward", "gradient", "jacobian"),
    batch: int = 1024,
    jac_batch: int = 256,
    repeats: int = 20,
    dtype: str | None = None,
    isolate: Literal["none", "case", "op"] = "none",
    label: str = "",
):
    """Time every selected case and write ``meta`` and ``results[case][op]`` as JSON.

    ``only`` and ``skip`` take families (MPS) or full case names; ``dtype``
    overrides the parameter dtype of every ansatz. ``isolate`` runs each case, or
    each operation of each case, in a fresh process, which makes the recorded
    peak memory that of the case or operation alone.
    """
    selected = select(CASES[cases], only, skip)
    options = ["--cases", cases, "--batch", batch, "--jac-batch", jac_batch]
    options += ["--repeats", repeats, *(["--dtype", dtype] if dtype else [])]
    options = [str(o) for o in options]

    def in_process(name):
        # Imported here so that the isolating parent never starts a JAX backend.
        from . import models as m

        try:
            result = m.benchmark(
                *m.build(*selected[name], dtype),
                batch=batch,
                jac_batch=jac_batch,
                repeats=repeats,
                ops=ops,
            )
        except Exception as e:  # the model itself does not build
            result = dict.fromkeys(ops, m.error(e))
        return m.meta(), result

    def in_children(name):
        parts = [ops] if isolate == "case" else [(op,) for op in ops]
        metas, results = zip(*(_isolated(name, part, options) for part in parts))
        return next(filter(None, metas), None), dict(
            item for result in results for item in result.items()
        )

    measure = in_process if isolate == "none" else in_children
    run = dict(label=label, cases=cases, batch=batch, jac_batch=jac_batch)
    run |= dict(repeats=repeats, ops=ops, isolate=isolate)
    record = dict(meta=None, results={})
    for name in selected:
        info, record["results"][name] = measure(name)
        if info and not record["meta"]:
            record["meta"] = info | run
        print(json.dumps({name: record["results"][name]}), flush=True)
        out.write_text(json.dumps(record, indent=1))


def compare(old: Positional[Path], new: Positional[Path], only: tuple[str, ...] = ()):
    """Print a Markdown table of two ``models`` runs with speed-up factors."""
    print(table(old, new, only))


def svd(
    batch: int = 1024,
    dtype: Literal["float32", "float64"] = "float64",
    bond_dims: tuple[int, ...] = (4, 6, 8),
    conditions: tuple[float, ...] = (1e2, 1e8),
    repeats: int = 5,
    skip: tuple[str, ...] = (),
    jacobi: bool = False,
):
    """Speed and accuracy of batched SVD routes at the PEPS truncation shapes.

    ``jacobi`` selects the Jacobi eigensolver in the eigh-based routes, the
    batched one on ROCm.
    """
    from .svd import run

    for row in run(batch, dtype, bond_dims, conditions, repeats, skip, jacobi):
        print(json.dumps(row), flush=True)


tyro.extras.subcommand_cli_from_dict(dict(models=models, compare=compare, svd=svd))
