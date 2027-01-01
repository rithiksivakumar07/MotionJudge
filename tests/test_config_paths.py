from pathlib import Path

from motionjudge.config import paths


def test_project_root_is_absolute():
    assert paths.PROJECT_ROOT.is_absolute()
    assert isinstance(paths.PROJECT_ROOT, Path)


def test_data_directories():
    assert paths.DATA_DIR == paths.PROJECT_ROOT / "data"
    assert paths.RAW_DATA_DIR == paths.DATA_DIR / "raw"
    assert paths.INTERIM_DATA_DIR == paths.DATA_DIR / "interim"
    assert paths.PROCESSED_DATA_DIR == paths.DATA_DIR / "processed"


def test_artifact_directories():
    assert paths.ARTIFACTS_DIR == paths.PROJECT_ROOT / "artifacts"
    assert paths.MODELS_DIR == paths.ARTIFACTS_DIR / "models"


def test_documentation_directories():
    assert paths.REPORTS_DIR == paths.PROJECT_ROOT / "reports"
    assert paths.CONFIGS_DIR == paths.PROJECT_ROOT / "configs"


def test_get_project_root():
    assert paths.get_project_root() == paths.PROJECT_ROOT