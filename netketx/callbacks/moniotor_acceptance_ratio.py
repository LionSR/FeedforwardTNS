"""Callable NetKet callbacks for legacy drivers."""


def _monitor(step, logged_data, **ratios):
    # Exact samplers have no acceptance ratio; fresh chains may not have one yet.
    available = {
        name: float(value) for name, value in ratios.items() if value is not None
    }
    logged_data.update(available)
    if step > 5 and any(value < 0.01 for value in available.values()):
        for name, value in available.items():
            print(f'logged_data["{name}"] = {value}')
        print("Acceptance ratio is too low! Quitting")
        return False
    return True


def MonitorAcceptanceRatioMixed(step, logged_data, driver):
    """Check both the doubled and diagonal chains."""
    return _monitor(
        step,
        logged_data,
        acceptance=getattr(driver.state.sampler_state, "acceptance", None),
        acceptance_diag=getattr(
            driver.state.diagonal.sampler_state, "acceptance", None
        ),
    )


def MonitorAcceptanceRatioPure(step, logged_data, driver):
    """Check the pure-state chain."""
    return _monitor(
        step,
        logged_data,
        acceptance=getattr(driver.state.sampler_state, "acceptance", None),
    )
