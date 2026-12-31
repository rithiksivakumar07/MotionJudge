"""Central configuration for MotionJudge."""

PROJECT_NAME = "MotionJudge"
PROJECT_VERSION = "0.1.0"

# MotionPercept dataset structure
MOTION_SEQUENCE_LENGTH = 60
NUM_SMPL_JOINTS = 25
NUM_BODY_JOINTS = 24
NUM_ROOT_TRANSLATION_COMPONENTS = 3

# Pairwise preference convention
PREFERRED_LABEL = 1
REJECTED_LABEL = 0

# Reproducibility
RANDOM_STATE = 42

# Historical grouped kinematic baseline
KINEMATIC_FEATURE_COUNT = 9

# Visual-temporal and articulation feature counts
VISUAL_TEMPORAL_FEATURE_COUNT = 11
ARTICULATION_FEATURE_COUNT = 7
FUSION_FEATURE_COUNT = 18

# Historical pilot model configuration
LOGISTIC_REGRESSION_C = 0.1
MODEL_FIT_INTERCEPT = False
MODEL_MAX_ITER = 2000
