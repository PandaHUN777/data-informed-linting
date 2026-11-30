import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

import dille
import dille.exceptions.safe as safe
from dille import api
from dille.util.dille_file_names import dille_file_name
from dille.util.virtual_file import virtual_tmp_dir, virtual_tmp_file

PIPELINE_SCRIPT = """
import pandas as pd
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("{data_path}")
X = StandardScaler().fit_transform(df)
"""


class TestDilleFileName:
    def test_prefixes_the_local_name_with_dille_and_the_version(self) -> None:
        file_name = dille_file_name("auxiliary.py", version="0.14.1")

        assert file_name == "dille_v0_14_1_auxiliary.py"

    def test_uses_the_version_of_dille_by_default(self) -> None:
        file_name = dille_file_name("auxiliary.py")

        assert file_name == f"dille_v{dille.__version__.replace('.', '_')}_auxiliary.py"

    def test_replaces_every_run_of_other_characters_than_letters_and_digits_in_the_version(self) -> None:
        file_name = dille_file_name("analysis", version="1.0.0rc1+g4f2.dirty")

        assert file_name == "dille_v1_0_0rc1_g4f2_dirty_analysis"

    def test_hides_hidden_files(self) -> None:
        file_name = dille_file_name("precomputed_{file_name}.pickle", hidden=True, version="0.14.1")

        assert file_name == ".dille_v0_14_1_precomputed_{file_name}.pickle"

    @pytest.mark.parametrize("version", ["0.14.1", "1.0.0rc1+g4f2.dirty", "2026.11"])
    def test_names_python_files_as_importable_modules(self, version: str) -> None:
        file_name = dille_file_name("auxiliary.py", version=version)

        assert Path(file_name).stem.isidentifier()

    @pytest.mark.parametrize("local_name", ["", "folder/script.py", "folder\\script.py"])
    def test_rejects_local_names_that_are_not_file_names(self, local_name: str) -> None:
        with pytest.raises(ValueError):
            dille_file_name(local_name)

    def test_rejects_versions_without_letters_or_digits(self) -> None:
        with pytest.raises(ValueError):
            dille_file_name("analysis", version="..")


def test_names_virtual_directories_after_their_local_name() -> None:
    with virtual_tmp_dir(name="analysis") as directory:
        directory_name = Path(directory).name

    assert directory_name.startswith(dille_file_name("analysis_"))


def test_names_virtual_files_after_their_local_name() -> None:
    with virtual_tmp_file(mode="w+", encoding="utf-8", name="script", extension=".py") as virtual_file:
        file_name = Path(virtual_file.name).name

    assert file_name.startswith(dille_file_name("script_"))
    assert file_name.endswith(".py")


def test_names_error_logs_as_dille_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(safe._SHARED_SAFETY_STATE, "file_handle", None)
    log_file = safe.create_shared_log_file()
    log_file.close()
    os.remove(log_file.name)

    file_name = Path(log_file.name).name

    assert file_name.startswith(dille_file_name("error_log_"))
    assert file_name.endswith(".log")


def test_names_all_files_in_the_analysis_directory_as_dille_files(tmp_path: Path) -> None:
    script_path = tmp_path.joinpath("script.py")
    script_path.write_text("def double(value):\n    return value * 2\n\n\nresult = double(1)\n", encoding="utf-8")
    files_by_directory: dict[Path, list[str]] = dict()

    def __record_transformed_files(paths: list[str]) -> None:
        for path in paths:
            directory = Path(path).parent
            files_by_directory[directory] = sorted(file.name for file in directory.iterdir())

    linter = Mock(check=Mock(side_effect=__record_transformed_files))
    api._do_analysis(linter, [str(script_path)])

    assert len(files_by_directory) == 1
    directory, file_names = next(iter(files_by_directory.items()))
    assert directory.parent.name.startswith(dille_file_name("analysis_"))
    transformed_file_name = dille_file_name("transformed_script.py")
    expected_file_names = [
        dille_file_name("auxiliary.py"),
        dille_file_name(f"source_map_{Path(transformed_file_name).stem}.pickle"),
        transformed_file_name,
    ]
    assert file_names == sorted(expected_file_names)


def test_names_the_pipeline_export_as_a_dille_file(tmp_path: Path) -> None:
    data_path = tmp_path.joinpath("data.csv")
    data_path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    script_path = tmp_path.joinpath("script.py")
    script_path.write_text(PIPELINE_SCRIPT.format(data_path=data_path), encoding="utf-8")

    # `extract` reconfigures the root logger with level FATAL, which would silence the logs that later tests inspect.
    with patch("dille.api._configure_logger"):
        output_path = api.extract(str(script_path), export_format="json")

    assert Path(output_path) == tmp_path.joinpath(dille_file_name("export_script.json"))
    assert Path(output_path).exists()
