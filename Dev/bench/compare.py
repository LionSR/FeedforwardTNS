"""Markdown table comparing the operations of two bench_models.py runs (old vs new).

    python compare.py old.json new.json [--ops forward,gradient,jacobian]

A cell reads ``old -> new (old/new x)``; a failed operation shows a short reason instead of a time.
"""

from __future__ import annotations

import argparse
import json

OPS = ("forward", "gradient", "jacobian")
REASONS = {"UNIMPLEMENTED": "fails (integer conv)", "NOT_FOUND": "fails (missing kernel)", "RESOURCE_EXHAUSTED": "out of memory"}


def load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def describe(meta: dict) -> str:
    return f"{meta.get('label') or 'run'} on {meta['host']} {meta['device']} x{meta['device_count']}, batch {meta['batch']}, jac batch {meta['jac_batch']}"


def reason(error: str) -> str:
    kind = error.split(":", 1)[-1].strip().split(":")[0].strip()
    return REASONS.get(kind, kind[:24])


def value(result: dict, op: str) -> tuple[float | None, str]:
    """Median milliseconds of one operation, or (None, why it failed / was not run)."""
    r = result.get(op)
    if r is None:
        return None, "not run"
    if "error" in r:
        return None, reason(r["error"])
    return 1e3 * r["median_s"], ""


def cell(old: dict, new: dict, op: str) -> str:
    x, ex = value(old, op)
    y, ey = value(new, op)
    xs, ys = (f"{x:.2f}" if x is not None else ex), (f"{y:.2f}" if y is not None else ey)
    ratio = f" ({x / y:.1f}x)" if x is not None and y is not None else ""
    return f"{xs} -> {ys}{ratio}"


def compile_cell(old: dict, new: dict, ops) -> str:
    def c(r, op):
        return f"{r[op]['compile_s']:.1f}" if "compile_s" in r.get(op, {}) else "-"
    return " / ".join(f"{c(old, op)}->{c(new, op)}" for op in ops)


def table(old: dict, new: dict, ops=OPS) -> str:
    lines = [f"old: {describe(old['meta'])}", f"new: {describe(new['meta'])}", ""]
    lines.append("| Model | " + " | ".join(f"{op.capitalize()} (ms)" for op in ops) + " | Compile old->new (s) |")
    lines.append("|---" * (len(ops) + 2) + "|")
    for name, a in old["results"].items():
        b = new["results"].get(name)
        if b is None:
            continue
        lines.append(f"| {name} | " + " | ".join(cell(a, b, op) for op in ops) + f" | {compile_cell(a, b, ops)} |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--ops", default=",".join(OPS))
    args = p.parse_args(argv)
    print(table(load(args.old), load(args.new), tuple(args.ops.split(","))))


if __name__ == "__main__":
    main()
