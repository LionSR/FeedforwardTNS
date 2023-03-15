def MonitorAcceptanceRatioMixed(step, logged_data, driver):
    """
    Monitor the acceptance ratio of the sampler for mixed states.
    """
    logged_data["acceptance"] = float(driver.state.sampler_state.acceptance)
    logged_data["acceptance_diag"] = float(
        driver.state.diagonal.sampler_state.acceptance
    )
    low_acceptance = logged_data["acceptance"] < 0.01 or logged_data["acceptance_diag"] < 0.01
    if step > 5 and low_acceptance:
        print(f'logged_data["acceptance"] = {logged_data["acceptance"]}')
        print(f'logged_data["acceptance_diag"] = {logged_data["acceptance_diag"]}')
        print("Acceptance ratio is too low! Quitting")
        return False
    return True


def MonitorAcceptanceRatioPure(step, logged_data, driver):
    """
    Monitor the acceptance ratio of the sampler for pure states.
    """
    logged_data["acceptance"] = float(driver.state.sampler_state.acceptance)
    low_acceptance = logged_data["acceptance"] < 0.01
    if step > 5 and low_acceptance:
        print(f'logged_data["acceptance"] = {logged_data["acceptance"]}')
        print("Acceptance ratio is too low! Quitting")
        return False

    return True
