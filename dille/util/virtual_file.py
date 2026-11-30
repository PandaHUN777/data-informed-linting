import contextlib
import tempfile
from typing import IO, Iterator

from dille.util.dille_file_names import dille_file_name

VIRTUAL_DIR = "/dev/shm"
_VIRTUAL_FILE_NAME = "virtual_file"
_VIRTUAL_DIRECTORY_NAME = "virtual_dir"


@contextlib.contextmanager
def virtual_file(
    file_contents: str,
    encoding: str = "utf-8",
    mode: str = "w+",
    *,
    name: str = _VIRTUAL_FILE_NAME,
    extension: str = ".py",
) -> Iterator[str]:
    with virtual_tmp_file(mode=mode, encoding=encoding, name=name, extension=extension) as input_file:
        input_file.write(file_contents)
        input_file.flush()
        yield input_file.name


@contextlib.contextmanager
def virtual_tmp_file(mode: str, encoding: str, *, name: str = _VIRTUAL_FILE_NAME, extension: str = ".py") -> Iterator[IO]:
    """
    Creates a temporary file in memory instead of writing it to disk. The file is named
    `dille_v<version>_<name>_<random><extension>` (see `dille.util.dille_file_names`).
    """
    with tempfile.NamedTemporaryFile(
        dir=VIRTUAL_DIR, prefix=dille_file_name(f"{name}_"), suffix=extension, mode=mode, encoding=encoding
    ) as input_file:
        yield input_file


@contextlib.contextmanager
def virtual_tmp_dir(*, name: str = _VIRTUAL_DIRECTORY_NAME) -> Iterator[str]:
    """
    Creates a temporary directory in memory instead of writing it to disk. The directory is named
    `dille_v<version>_<name>_<random>` (see `dille.util.dille_file_names`). Yields the path to the directory as a string.
    """
    with tempfile.TemporaryDirectory(dir=VIRTUAL_DIR, prefix=dille_file_name(f"{name}_")) as temp_dir_path:
        yield temp_dir_path
