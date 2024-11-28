import os
from pathlib import Path


def paths_exist(*paths: "Path | str") -> bool:
    for path in paths:
        if not isinstance(path, Path):
            path = Path(path)
        if not os.path.exists(path):
            return False
    return True
