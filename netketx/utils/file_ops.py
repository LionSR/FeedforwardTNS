"""Paths for legacy checkpoints and study records."""

import re
from pathlib import Path


def ensure_dir(filename):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)


def find_matching_file(directory, base_filename, extension):
    """Find the greatest numeric continuation, treating model names literally."""
    folder = Path(directory)
    pattern = re.compile(
        re.escape(base_filename) + r"(?:_Continued(\d+))?" + re.escape(extension)
    )
    if not folder.is_dir():
        return None, None
    best = None
    highest = -2
    for path in folder.iterdir():
        match = pattern.fullmatch(path.name)
        if match and path.is_file():
            step = int(match[1]) if match[1] else -1
            if step > highest:
                best, highest = path, step
    return (str(best), best.stem) if best is not None else (None, None)
