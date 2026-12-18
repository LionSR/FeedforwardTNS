"""Stop a run whose Metropolis chains no longer move."""

THRESHOLD = 0.01
PATIENCE = 5


def stop_on_low_acceptance(step, logged_data, driver) -> bool:
    """Log the acceptance of every chain set and stop once one falls below 1%."""
    states = {"acceptance": driver.state}
    if diagonal := getattr(driver.state, "diagonal", None):
        states["acceptance_diagonal"] = diagonal
    # Exact samplers have no acceptance, and fresh chains none yet.
    ratios = {
        name: float(rate)
        for name, state in states.items()
        if (rate := getattr(state.sampler_state, "acceptance", None)) is not None
    }
    logged_data |= ratios
    if step > PATIENCE and any(rate < THRESHOLD for rate in ratios.values()):
        print(f"Acceptance {ratios} fell below {THRESHOLD}: stopping.")
        return False
    return True
