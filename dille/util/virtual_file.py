import datetime
import string
import secrets
import tempfile
from typing import Optional
import contextlib

DATETIME_FORMAT = "%Y%m%d_%H%M%S"
VIRTUAL_DIR = "/dev/shm"


def generate_safe_filename(prefix: str, extension: str) -> str:
    timestamp = datetime.datetime.now().strftime(DATETIME_FORMAT)
    alphabet = string.ascii_lowercase + string.digits
    random_str = ''.join(secrets.choice(alphabet) for _ in range(8))
    return f"{prefix}_{timestamp}_{random_str}{extension}"


@contextlib.contextmanager
def virtual_file(file_contents, encoding: str = 'utf-8', mode: str = 'w+', filename: Optional[str] = None):
    with virtual_tmp_file(mode=mode, filename=filename, encoding=encoding) as input_file:
        input_file.write(file_contents)
        input_file.flush()
        yield input_file.name


@contextlib.contextmanager
def virtual_tmp_file(mode: str, encoding,  filename: Optional[str] = None):
    # Creates file in memory instead of writing it to disk.
    if filename is None:
        filename = generate_safe_filename(prefix='_virtual_file', extension='.py')
    with tempfile.NamedTemporaryFile(dir=VIRTUAL_DIR, suffix=filename, mode=mode, encoding=encoding) as input_file:
        yield input_file


@contextlib.contextmanager
def virtual_tmp_dir(prefix: Optional[str] = None):
    """
    Creates a temporary directory in memory instead of writing it to disk.
    Yields the path to the directory as a string.
    """
    if prefix is None:
        prefix = "_virtual_dir_"

    with tempfile.TemporaryDirectory(dir=VIRTUAL_DIR, prefix=prefix) as temp_dir_path:
        yield temp_dir_path
