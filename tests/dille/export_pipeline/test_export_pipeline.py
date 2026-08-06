import tempfile
from pathlib import Path
import json

from dille.base.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.extract_pipeline.pipeline_exporter import PipelineExporter
from dille.api import extract

from tests.resources.resource_management import load_data_based_script
from tests.util.checker_test_case_with_args import DilleCheckerTestCase

TEST_EXPORT_FOLDER = "./tmp/"

if not Path(TEST_EXPORT_FOLDER).exists():
    import os

    os.makedirs(Path(TEST_EXPORT_FOLDER).absolute().resolve())


class TestPipelineExport(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_KWARGS = {"config": DatasetApiConflictCheckerConfig()}

    def setup_method(self):
        super().setup_method()
        self.linter.disable("all")

    def test_export_pipeline_to_puml(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_standard_scaler", ["numeric_uniform_dataset"])
        _ = self.walk_script(script)

        exporter = PipelineExporter(self.checker)
        with tempfile.NamedTemporaryFile(dir=TEST_EXPORT_FOLDER, suffix=".puml") as tmp_file:
            exporter.export(Path(tmp_file.name))

            _ = tmp_file.read()
            # TODO: Add a proper test here.

    #             expected = """

    # """
    #             assert expected == exported

    def test_export_pipeline_to_json(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_standard_scaler", ["numeric_uniform_dataset"])
        _ = self.walk_script(script)

        exporter = PipelineExporter(self.checker, export_format="json")
        with tempfile.NamedTemporaryFile(dir=TEST_EXPORT_FOLDER, suffix=".json") as tmp_file:
            exporter.export(Path(tmp_file.name))

            _ = tmp_file.read()
            # TODO: Add a proper test here.


#             expected = """

# """
#             assert expected == exported


    # def test_no_cross_contamination(self):
    #     def _extract_for_model(model: str) -> dict:
    #         with tempfile.TemporaryDirectory() as temp_dir_str:
    #             file_path = Path(temp_dir_str).joinpath('model.py')
    #             with open(file_path, 'w+') as file:
    #                 file.write(model)
    #                 file.flush()
    #                 extract(str(file_path), export_format='json')
    #             output_path = file_path.with_suffix(".export.json")
    #             with open(output_path, 'r') as output_file:
    #                 exported_model = output_file.read()
    #                 output_file.flush()
    #                 exported_model = json.loads(exported_model)
    #         return exported_model

    #     model_a = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
    #     exported_model_a = _extract_for_model(model_a)

    #     model_b = load_data_based_script("simple_standard_scaler", ["numeric_uniform_dataset"])
    #     exported_model_b = _extract_for_model(model_b)


    #     pass

