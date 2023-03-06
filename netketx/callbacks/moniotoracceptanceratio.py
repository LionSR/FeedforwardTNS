from dataclasses import dataclass
from typing import Optional, Union

import numpy as np



def MonitorAcceptanceRatioMixed(step, logged_data, driver):
    """
    Monitor the acceptance ratio of the sampler.
    """
    logged_data["acceptance"] = float(driver.state.sampler_state.acceptance)
    logged_data["acceptance_diag"] = float(
        driver.state.diagonal.sampler_state.acceptance
    )
    if step > 1 and (
        logged_data["acceptance"] < 0.01 or logged_data["acceptance_diag"] < 0.01
    ):
        print('logged_data["acceptance"]=', logged_data["acceptance"])
        print('logged_data["acceptance_diag"]=', logged_data["acceptance_diag"])
        print(f"Acceptance ratio is too low! Quitting")
        return False
    else:
        return True


def MonitorAcceptanceRatioPure(step, logged_data, driver):
    """
    Monitor the acceptance ratio of the sampler.
    """
    logged_data["acceptance"] = float(driver.state.sampler_state.acceptance)
    if step > 1 and logged_data["acceptance"] < 0.01:
        print('logged_data["acceptance"]=', logged_data["acceptance"])
        print(f"Acceptance ratio is too low! Quitting")
        return False
    else:
        return True
