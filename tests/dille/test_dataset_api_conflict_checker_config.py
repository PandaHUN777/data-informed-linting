
from pathlib import Path
from dille.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig

def test_to_dict():
    # Arrange
    config = DatasetApiConflictCheckerConfig(
        data_backend="rapid_csv",
        sample_size=100,
        p_value=0.1,
        store_final_state=True,
        fail_rules_on_dille_exception=True
    )

    # Act
    config_dict = config.to_dict()

    print(config_dict)

    # Assert
    assert config_dict["data_backend"] == "rapid_csv"
    assert config_dict["sample_size"] == 100
    assert config_dict["p_value"] == 0.1
    assert config_dict["store_final_state"] is True
    assert config_dict["fail_rules_on_dille_exception"] is True
    
    # Check default values are also present and correct
    assert "data_state_storage_path" in config_dict
    assert isinstance(config_dict["data_state_storage_path"], str)
    assert "rule_definition_path" in config_dict
    assert isinstance(config_dict["rule_definition_path"], str)
    assert "guarantee_definition_path" in config_dict
    assert isinstance(config_dict["guarantee_definition_path"], str)
    