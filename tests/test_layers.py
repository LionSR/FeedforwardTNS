"""The packages of netketx form layers."""

import ast
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).parents[1] / "netketx"

# A package imports only packages that stand before its own, and never in a function.
ORDER = (
    *("_batch", "_terms", "_triton", "jax", "nn", "observable"),
    *("chains", "peps", "optimizer", "models", "operator", "sampler", "vqs"),
    *("driver", "callbacks", "experiment"),
)


def imported_packages(path):
    """Every package of netketx that a file imports, and whether a function does it."""
    tree = ast.parse(path.read_text())
    package = ".".join(path.relative_to(ROOT.parent).parts[:-1])
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    inside = {
        id(node)
        for function in ast.walk(tree)
        if isinstance(function, functions)
        for node in ast.walk(function)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            names = [f"{module}.{alias.name}" for alias in node.names]
        else:
            continue
        for name in names:
            library, _, rest = name.partition(".")
            if library == "netketx":
                yield rest.partition(".")[0], id(node) in inside


def test_packages_import_downwards():
    wrong = []
    for path in sorted(ROOT.rglob("*.py")):
        own = path.relative_to(ROOT).with_suffix("").parts[0]
        if own == "__init__":
            continue
        assert own in ORDER, f"{own} has no place in ORDER"
        allowed = {own, *ORDER[: ORDER.index(own)]}
        if own == ORDER[-1]:
            allowed.add("")  # import netketx
        wrong += [
            f"{path.relative_to(ROOT)} imports {name or 'netketx'}"
            for name, deferred in imported_packages(path)
            if name not in allowed or (deferred and name != own)
        ]
    assert not wrong
