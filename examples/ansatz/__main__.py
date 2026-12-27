import tyro

from .compare import compare, exact


def main(beta: float | None = None, L: int = 4, steps: int = 100, samples: int = 512):
    """Compare every ansatz family with the exact result.

    Without --beta by the energy of ground states, else by the free energy βE − S₂.
    L must be at least 4.
    """
    minimum = exact(L, beta)
    table = compare(beta, L=L, steps=steps, samples=samples)
    key = "Energy" if beta is None else "FreeEnergy"
    columns = ["ansatz.type", "run", "step", "parameters", key, "error"]
    print(table.sort_values(key)[columns].to_string(index=False))
    print(f"exact {key} {minimum:.6f}")


tyro.cli(main)
