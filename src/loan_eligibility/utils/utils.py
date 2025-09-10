import os
import uuid
import json
import pickle
import pandas as pd
from pathlib import Path
from typing import Union
from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException
from loan_eligibility.config import load_config as config
# -------------------------------
# General Utilities
# -------------------------------
def generate_uuid() -> str:
    """Generate a UUID string without dashes."""
    job_id = str(uuid.uuid4()).replace("-", "")
    logging.info(f"Generated job ID: {job_id}")
    return job_id

def check_dataset_sanity(df: pd.DataFrame) -> bool:
    """Check if DataFrame has any nulls. Raise error if found."""
    try:
        nulls = df.isnull().sum()
        null_columns = nulls[nulls > 0].index.tolist()
        if not null_columns:
            return True
        raise CustomException(Exception(f"Null values found in columns: {null_columns}"))
    except Exception as e:
        logging.error("Failed dataset sanity check")
        raise CustomException(e)

# -------------------------------
# File I/O Utilities
# -------------------------------
def save_csv(df: pd.DataFrame, path: Path):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        logging.info(f"Saved CSV to {path}")
    except Exception as e:
        logging.error("Failed to save CSV")
        raise CustomException(e)

def load_csv(path: Union[str, Path]) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception as e:
        logging.error("Failed to load CSV")
        raise CustomException(e)

def save_pickle(obj, path: Path):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        logging.info(f"Saved pickle to {path}")
    except Exception as e:
        logging.error("Failed to save pickle")
        raise CustomException(e)

def load_pickle(path: Path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        logging.error("Failed to load pickle")
        raise CustomException(e)

def save_json(data: dict, path: Path):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f)
        logging.info(f"Saved JSON to {path}")
    except Exception as e:
        logging.error("Failed to save JSON")
        raise CustomException(e)

def load_json(path: Path) -> dict:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        logging.error("Failed to load JSON")
        raise CustomException(e)

def save_html_report(result, path:Path ):
    """
    Save a Deepchecks HTML report to the given path.
    Ensures the parent directory exists.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        result.save_as_html(file=str(path),connected=True,requirejs=False,as_widget=False)
        logging.info(f"[Utils] Saved HTML report to {path}")
    except Exception as e:
        logging.error(f"[Utils] Failed to save HTML report to {path}")
        raise CustomException(e)


def get_deployed_model_path() -> Path:
    """
    Fetch the deployed model path as listed in deploy_report.json.
    """
    try:
        deploy_report_path = config.PATH_DIR_ARTIFACTS / "model" / "deploy_report.json"
        if not deploy_report_path.exists():
            raise CustomException(Exception(f"[Utils] deploy_report.json not found at {deploy_report_path}"))

        with open(deploy_report_path, "r") as f:
            report = json.load(f)

        model_filename = report.get("prediction_model")
        if not model_filename:
            raise CustomException(Exception("[Utils] 'prediction_model' key missing in deploy_report.json"))

        model_path = config.PATH_DIR_ARTIFACTS / "model" / model_filename
        if not model_path.exists():
            raise CustomException(Exception(f"[Utils] Deployed model file not found: {model_path}"))

        logging.info(f"[Utils] Loaded deployed model path: {model_path}")
        return model_path

    except Exception as e:
        raise CustomException(e)
    

def get_latest_deployed_model_path() -> Path:
    """
    Returns the full path to the latest deployed model using deploy_report.json.
    """
    try:
        deploy_report_path = config.PATH_DIR_MODELS / "deploy_report.json"
        if not deploy_report_path.exists():
            raise CustomException(Exception("[Utils] deploy_report.json does not exist."))

        with open(deploy_report_path, "r") as f:
            deploy_report = json.load(f)

        model_filename = deploy_report.get("prediction_model")
        if not model_filename:
            raise CustomException(Exception("[Utils] prediction_model key not found in deploy_report.json"))

        model_path = config.PATH_DIR_MODELS / model_filename
        if not model_path.exists():
            raise CustomException(Exception(f"[Utils] Model file not found at: {model_path}"))

        logging.info(f"[Utils] Found deployed model at: {model_path}")
        return model_path

    except Exception as e:
        raise CustomException(e)