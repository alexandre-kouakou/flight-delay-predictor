from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
OUTPUTS = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUTS / "models"

# Reproducibility
RANDOM_SEED = 42

# Problem definition
DELAY_THRESHOLD_MINUTES = 15
TRAIN_MONTHS = [1]    # January DATA_RAW / "Reporting_Carrier_On_Time_Performance_Jan_2024.csv"
VAL_MONTHS = [2]      # February 2024 DATA_RAW / "Reporting_Carrier_On_Time_Performance_Fev_2024.csv"
TEST_MONTHS = [3]   # March 2024 DATA_RAW / "Reporting_Carrier_On_Time_Performance_March_2024.csv"
COLUMNS_DROPPED = ["CANCELLED", "DIVERTED"]
FINAL_RUN_ID = 4