from typing import Mapping

from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.extract_pipeline.pipeline_extracter import PipelineNode


class BaseFormatter:
    KEY = ""

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        raise DilleNotImplementedError()
