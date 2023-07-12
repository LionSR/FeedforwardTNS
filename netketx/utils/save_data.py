import os
from copy import deepcopy
import h5py

from .file_ops import ensure_dir


def save_data_vqs_to_hdf5(filename, data_vqs):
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
    dirName = "Data_hdf5"
    full_filename = f"{dirName}/{filename}.h5"
    ensure_dir(full_filename)
    with h5py.File(full_filename, "w") as f:
        for key, value in data.items():
            f.create_dataset(key, data=value)


def write_to_hdf5(data, dirName, filename):
    # Determine the full filename
    full_filename = os.path.join(dirName, filename + ".h5")

    # Open the file in write mode
    with h5py.File(full_filename, 'w') as hf:
        # Iterate over the items in the dictionary
        for key, sub_dict in data.items():
            # Create a group for each key
            if hasattr(sub_dict, "to_compound"):
                sub_dict = sub_dict.to_compound()[1]
                group = hf.create_group(key)
                # Iterate over the items in the sub-dictionary
                for sub_key, value in sub_dict.items():
                    # Save each item as a dataset in the group
                    group.create_dataset(sub_key, data=value)
            else:
                hf.create_dataset(key, data=sub_dict)

def read_from_hdf5(dirName, filename):
    # Determine the full filename
    
    full_filename = os.path.join(dirName, filename + ".h5")

    # Define a function to handle both groups and datasets
    def handle_item(item):
        if isinstance(item, h5py.Group):
            return {sub_key: handle_item(sub_item) for sub_key, sub_item in item.items()}
        else:  # item is a dataset
            return item[()]

    # Open the HDF5 file
    with h5py.File(full_filename, "r") as hf:
        # Recover the structure of the HDF5 file
        data = {key: handle_item(item) for key, item in hf.items()}

    return data