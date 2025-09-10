import sys
from pathlib import Path
from datetime import datetime
from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException
from dotenv import load_dotenv, find_dotenv
import os
import loan_eligibility
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"
sys.path.append(str(SRC_PATH))
# === Load environment variables from .env ===
# load_dotenv(find_dotenv())  # this will load variables from .env into the environment

# === Get DB URL from environment variable ===
DB_URL = os.getenv("SUPABASE_DB_URL")
if not DB_URL:
    raise CustomException(Exception("SUPABASE_DB_URL not loaded from config."))
else:
    logging.info("SUPABASE DB URL loaded successfully config")
logging.info("[INFO] Project root")
logging.info(PROJECT_ROOT)
logging.info("[INFO] src/ path added to sys.path")
PATH_TO_CREDENTIALS = PROJECT_ROOT  / "loan_eligibility" / "config" / "creds.json"
PATH_TO_APP_SHELL = PROJECT_ROOT / "scripts" / "app.sh"
PATH_DIR_ARTIFACTS = PROJECT_ROOT / "artifacts"
PATH_DIR_DATA = PATH_DIR_ARTIFACTS / "data"
PATH_DIR_DATA_RAW = PATH_DIR_ARTIFACTS / "data"/"raw"
PATH_DIR_DATA_PROCESSED = PATH_DIR_ARTIFACTS / "data"/"processed"
PATH_DIR_MODELS = PATH_DIR_ARTIFACTS / "models"
PATH_DIR_REPORTS = PATH_DIR_ARTIFACTS / "reports"

# General configurations
RANDOM_SEED = 42
TEST_SPLIT_SIZE = 0.3
PROB_THRESHOLD = 0.5
SPLIT_METHOD = "time based"  # or "random"

# Thresholds
MODEL_DEGRADATION_THRESHOLD = 0.1
ASSOCIATION_DEGRADATION_THRESHOLD = 0.3
MODEL_PERFORMANCE_THRESHOLD = 0.7
MODEL_PERFORMANCE_METRIC = "auc"

# Columns
IDENTIFIERS = ['loan_id', 'customer_id']
TARGET = 'loan_status'
DATETIME_VARS = ['application_time']
EXC_VARIABLES = ['application_time']

# Encoding and Scaling
PURPOSE_ENCODING_METHOD = "weighted ranking"  # Options: "ranking", "one-hot", "weighted ranking", "relative ranking"
RESCALE_METHOD = "standardize"               # Options: "standardize", "minmax", None

# Feature Groups
CAT_VARS = [
    'term', 'home_ownership', 'purpose', 'years_in_current_job'
]

NUM_VARS = [
    'current_loan_amount', 'credit_score', 'monthly_debt', 'annual_income',
    'years_of_credit_history', 'months_since_last_delinquent', 'no_of_open_accounts',
    'current_credit_balance', 'max_open_credit', 'bankruptcies', 'tax_liens',
    'no_of_properties', 'no_of_cars', 'no_of_children', 'no_of_credit_problems'
]

PREDICTORS = [
    *NUM_VARS, *CAT_VARS,
    "application_year", "application_month", "application_week", "application_day", "application_season",
    "current_credit_balance_ratio"
]

# Workflow stages and statuses
STAGES = [
    "etl", "preprocess", "training", "testing", "inference", "postprocess",
    "preprocess-training", "preprocess-inference", "report", "driftcheck",
    "etl_report", "raw_data_drift-report", "deploy"
]

STATUS = ["pass", "fail", "skipped", "started"]
JOB_TYPES = ["training", "inference", None]
