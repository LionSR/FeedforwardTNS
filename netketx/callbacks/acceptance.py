"""Stop a run whose Metropolis chains no longer move."""

THRESHOLD = 0.01
PATIENCE = 5


def stop_on_low_acceptance(step, logged_data, driver) -> bool:
    """Stop once a set of chains accepts fewer than 1% of its moves.

    It reads the entries ``acceptance`` and ``acceptance_diag`` that the drivers log.
    Exact samplers have none.
    """
    rates = {
        name: float(rate)
        for name, rate in logged_data.items()
        if name.startswith("acceptance")
    }
    if step > PATIENCE and any(rate < THRESHOLD for rate in rates.values()):
        print(f"Stopped at step {step}: too few accepted moves, {rates}.")
        return False
    return True
