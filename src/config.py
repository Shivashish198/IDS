from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT/'data'/'raw'

MODEL_DIR = PROJECT_ROOT/'models'
INTERIM_PATH = PROJECT_ROOT/'data'/'interim'
CLEANED_PATH = PROJECT_ROOT/'data'/'cleaned'

DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
TARGET = ' Label'

RANDOM_STATE = 42
TEST_SIZE = 0.3