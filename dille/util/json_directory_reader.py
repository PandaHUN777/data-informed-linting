import logging
from collections.abc import Callable, Generator, Mapping, Sequence, Set
from functools import partial
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class DirectoryReaderException(Exception):
    _PREFIX = "Could not load from"

    def __init__(self, path: str, *args):
        self.path = path
        super().__init__(DirectoryReaderException._PREFIX, *args)


class DirectoryReader:
    def __init__(self, root: Path | str, path_filter: Optional[Callable[[Path], bool]] = None, is_nested: bool = False):
        if isinstance(root, str):
            root = Path(root)
        self._root = root
        self._path_filter = path_filter
        self._is_nested = is_nested

    def load(self) -> Sequence[Path, Mapping]:
        if not (self._root.exists() and self._root.is_dir()):
            raise NotADirectoryError(f"Cannot find ruleset directory: {self._root}")
        files = self._iterate_through_files(self._root)
        return files

    def _iterate_through_files(self, path: Path) -> Generator[Mapping, None, None]:
        for entry in path.iterdir():
            if self._path_filter is None or (self._path_filter and self._path_filter(entry)):
                if entry.is_file():
                    yield entry
                elif self._is_nested and entry.is_dir():
                    yield from self._iterate_through_files(entry)


def filter_underscored_files(path: Path) -> bool:
    is_kept = not path.name.startswith("_")
    return is_kept


def create_filter_with_filename(blacklist: Optional[Set] = None, whitelist: Optional[Set] = None) -> Callable[[Path], bool]:
    f = partial(filter_with_filename, blacklist=blacklist, whitelist=whitelist)
    return f


def filter_with_filename(path: Path, blacklist: Optional[Set] = None, whitelist: Optional[Set] = None) -> bool:
    if blacklist is None or path in blacklist:
        return False
    if whitelist is not None and path not in whitelist:
        return False
    return True
