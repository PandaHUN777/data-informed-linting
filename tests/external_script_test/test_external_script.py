import logging
from pathlib import Path

from dille.api import analyze, extract

SCRIPT_PATH = Path(__file__).parent.joinpath("data")
SCRIPT_PATH = SCRIPT_PATH.joinpath("my_test_file.py")

logger = logging.getLogger(__name__)


def only_when_file_exists(func):
    """Wrapper that automatically skips a test when the SCRIPT_PATH does not exist."""

    def wrapper(*args, **kwargs):
        if not SCRIPT_PATH.exists() or SCRIPT_PATH.is_dir():
            logger.info("Skipping test because the testing target file does not exist.")
            return
        return func(*args, **kwargs)

    return wrapper


class TestExternalScript:
    """
    Utility test case that allows you to run the linter with a specific external script.
    If you want to use this, either don't push the changes to this script, or copy it to
    `test_external_script_copy.py`. That file is ignored by the .gitignore.
    """

    @only_when_file_exists
    def test_api_extract(self):
        extract(str(SCRIPT_PATH), verbose=True, export_format="puml")
        pass

    @only_when_file_exists
    def test_api_analyze(self):
        config = {"load_depricated_guarantees": True}
        detected_faults = analyze([str(SCRIPT_PATH)], config=config, dille_only=True, verbose=True)
        print(detected_faults)
        pass
