import tyro

from .compare import compare, exact_energy


def main(beta: float | None = None, L: int = 4, steps: int = 100, samples: int = 512):
    """Compare every ansatz family; without --beta, against the exact ground energy."""
    table = compare(beta, L=L, steps=steps, samples=samples)
    key = "Energy" if beta is None else "FreeEnergy"
    print(table.sort_values(key)[["ansatz.type", "run", key]].to_string(index=False))
    if beta is None:
        print(f"exact ground energy {exact_energy(L):.6f}")


tyro.cli(main)
