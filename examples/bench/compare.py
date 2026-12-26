"""A Markdown table of two model-benchmark runs, before and after."""

import json
from pathlib import Path

from .cases import select


def _ms(result: dict, op: str) -> float | str:
    """Median milliseconds of one operation, or why there is none."""
    r = result.get(op)
    if r is None:
        return "not run"
    return 1e3 * r["median_s"] if "median_s" in r else r["error"].split(":")[0]


def _cell(old: dict, new: dict, op: str) -> str:
    a, b = _ms(old, op), _ms(new, op)
    both = not isinstance(a, str) and not isinstance(b, str)
    show = lambda v: v if isinstance(v, str) else f"{v:.2f}"
    return f"{show(a)} → {show(b)}" + (f" ({a / b:.1f}×)" if both else "")


def _describe(m: dict) -> str:
    return (
        f"{m['label'] or 'run'}: {m['device']} × {m['device_count']}, "
        f"batch {m['batch']}, Jacobian batch {m['jac_batch']}, "
        f"JAX {m['jax']}, NetKet {m['netket']}"
    )


def table(old: Path, new: Path, only: tuple[str, ...] = ()) -> str:
    """Median times in milliseconds of the cases both runs hold, with speed-ups."""
    old, new = (json.loads(Path(p).read_text()) for p in (old, new))
    ops = old["meta"]["ops"]
    shared = select(old["results"], only).keys() & new["results"].keys()
    rows = [
        f"| {name} | " + " | ".join(_cell(a, new["results"][name], op) for op in ops)
        for name, a in old["results"].items()
        if name in shared
    ]
    return "\n".join(
        [
            f"Before, {_describe(old['meta'])}",
            f"After, {_describe(new['meta'])}",
            "",
            "| Case | " + " | ".join(f"{op} (ms)" for op in ops) + " |",
            "|---" * (len(ops) + 1) + "|",
            *(row + " |" for row in rows),
        ]
    )
