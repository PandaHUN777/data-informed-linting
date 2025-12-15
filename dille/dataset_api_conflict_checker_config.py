from dataclasses import dataclass
from pathlib import Path
import logging
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetApiConflictCheckerConfig:
    # TODO: This is currently not being used anywhere meaningful.
    data_backend: str = "rapid_csv"

    # Sampling-based backend configs.
    sample_size: int = 400
    p_value: float = 0.05

    # Data storage
    # TODO: This is currently not implemented
    store_final_state: bool = False
    data_state_storage_path: Path = Path(
        __file__).parent.parent.joinpath("data").joinpath("state_storage")

    # Flag config
    fail_rules_on_dille_exception: bool = False

    # Resources.
    precomputed_properties_path: Path | None = None
    rule_definition_path: Path = Path(__file__).parent.joinpath(
        "rules").joinpath("definitions")
    guarantee_definition_path: Path = Path(__file__).parent.joinpath(
        "guarantees").joinpath("definitions")

    def __post_init__(self):
        assert self.data_backend in {
            'rapid_csv', 'precomputed', 'complete_dataset'}
        if self.data_backend == "precomputed":
            assert self.precomputed_properties_path is not None
        assert self.sample_size is None or self.sample_size > 0, "If sample size is set, it must be > 0"
        assert self.p_value >= 0 and self.p_value <= 1, "P-value must be in [0, 1]"
        logger.info(self)

    @classmethod
    def from_dict(dictionary: dict[str, Any]) -> "DatasetApiConflictCheckerConfig":
        """
        Factory method that allows you to build a DatasetApiConflictCheckerConfig
        with pre-specified config parameters
        """
        new_config = DatasetApiConflictCheckerConfig(**dictionary)
        return new_config
