def mycb(step, logged_data, driver):
    logged_data["acceptance"] = float(driver.state.sampler_state.acceptance)
    logged_data["acceptance_diag"] = float(driver.state.diagonal.sampler_state.acceptance)
    if logged_data["acceptance"]<0.01 or logged_data["acceptance_diag"]<0.01:
        print("Acceptance ratio is too low! Quitting")
        return False
    else:
        return True