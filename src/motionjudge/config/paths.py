from pathlib import Path


# Project root: D:\MotionJudge
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model and experiment artifacts
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"

# Documentation and reports
REPORTS_DIR = PROJECT_ROOT / "reports"

# Project configuration
CONFIGS_DIR = PROJECT_ROOT / "configs"


def get_project_root() -> Path:
    """Return the absolute MotionJudge project root."""
    return PROJECT_ROOT
