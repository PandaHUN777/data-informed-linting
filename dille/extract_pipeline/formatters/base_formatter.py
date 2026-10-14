from typing import Mapping

from dille.extract_pipeline.pipeline_extracter import PipelineNode


class BaseFormatter:
    KEY = ""

    def __init__(self) -> None:
        if len(self.KEY) == 0:
            raise ValueError("KEY must be set to something.")

    def export(self, pipelines: Mapping[str, PipelineNode]) -> str:
        raise NotImplementedError()
