import os
import re
import glob
import flax


def ensure_dir(filename):
    dirname = os.path.dirname(filename)
    if dirname:
        try:
            os.makedirs(dirname)
        except OSError:
            pass


def find_matching_file(directory, base_filename, extension):
    pattern = re.compile(f"{base_filename}_Continued(\d+){extension}")

    all_files = glob.glob(os.path.join(directory, f"{base_filename}*{extension}"))

    best_match = None
    best_iters = -1

    for filepath in all_files:
        filename = os.path.basename(filepath)

        match = pattern.match(filename)
        if match:
            completed_iters = int(match.group(1))
            if completed_iters > best_iters:
                best_match = filepath
                best_iters = completed_iters
        elif best_match is None and f"{base_filename}{extension}" == filename:
            best_match = filepath

    return best_match


def load_latest_variational_state(directory, base_filename, variational_state):
    filepath = find_matching_file(directory, base_filename, ".mpack")

    if filepath is not None:
        print(f"File found: {filepath}, continuing from there")
        with open(filepath, "rb") as file:
            variational_state.variables = flax.serialization.from_bytes(variational_state.variables, file.read())

        continued_niters = re.search(r"_Continued(\d+)", filepath)
        total_continued_niters = int(continued_niters.group(1)) if continued_niters else 0
        return total_continued_niters, variational_state
    else:
        print("File does not exist")
        return 0, variational_state



def load_variational_state_mps_from_previous_mps():
    return None


def load_variational_state_rbm_from_previous_rbm():
    return None