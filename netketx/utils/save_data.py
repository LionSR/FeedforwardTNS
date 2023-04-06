import os
from copy import deepcopy
import h5py

from .load_state import ensure_dir


def save_data_to_hdf5(file_name, data_vqs):
    data = deepcopy(data_vqs)

    # Identify keys with 'Mean' and 'Sigma'
    keys_with_mean_sigma = [key for key in data_vqs if isinstance(data_vqs[key], dict) and "Mean" in data_vqs[key] and "Sigma" in data_vqs[key]]

    # Extract the "real" part of the mean and the "Sigma" part for the identified entries
    for key in keys_with_mean_sigma:
        mean_data = data_vqs[key]["Mean"]
        if isinstance(mean_data, dict):
            data[key] = mean_data["real"] if "real" in mean_data else mean_data
        else:
            data[key] = mean_data
        data[f"{key}_err"] = data_vqs[key]["Sigma"]

    # Identify keys with 'value'
    keys_with_value = [key for key in data_vqs if isinstance(data_vqs[key], dict) and "value" in data_vqs[key]]

    # Replace the keys with 'value' entries with their values
    for key in keys_with_value:
        data[key] = data_vqs[key]["value"]

    # Remove 'acceptance' and 'acceptance_diag' from the data dictionary
    keys_to_remove = ["acceptance", "acceptance_diag"]
    for key in keys_to_remove:
        data.pop(key, None)

    # Save the modified data_vqs dictionary into an HDF5 file
    file_path = f"Data_hdf5/{file_name}.hdf5"
    ensure_dir(file_path)
    with h5py.File(file_path, "w") as f:
        for key, value in data.items():
            f.create_dataset(key, data=value)
