import os
import pandas as pd
import datetime
from pathlib import Path
from sklearn.ensemble import BaseEnsemble
from loan_eligibility.config import load_config as config
from loan_eligibility.utils.utils import (
    load_pickle, load_csv, generate_uuid,
    get_latest_deployed_model_path
)
from loan_eligibility.data.database import collect_data
from loan_eligibility.preprocess.preprocessing import preprocess_data
from loan_eligibility.exception import CustomException
from loan_eligibility.logger import logging


def load_latest_model() -> BaseEnsemble:
    """
    Loads the most recently deployed model from artifacts/model directory.
    """
    try:
        model_path = get_latest_deployed_model_path()
        model = load_pickle(model_path)
        logging.info(f"[Inference] Loaded deployed model from {model_path}")
        return model
    except Exception as e:
        raise CustomException(e)


def batch_inference(
    job_id: str,
    ref_job_id: str,
    start_date: datetime.date,
    end_date: datetime.date = datetime.date.today(),
    predictors: list = config.PREDICTORS
) -> dict:
    """
    Runs batch inference on collected data between start_date and end_date.
    """
    try:
        # Step 1: Collect & preprocess
        raw_path = collect_data(start_date, end_date, job_id)
        raw_df = load_csv(raw_path)

        preprocess_data(
            df=raw_df,
            mode="inference",
            job_id=job_id,
            ref_job_id=ref_job_id,
            rescale=False
        )

        processed_path = config.PATH_DIR_DATA_PROCESSED/f"{job_id}_inference.csv"
        df = load_csv(processed_path)

        # Step 2: Load model and predict
        model = load_latest_model()
        df['prediction'] = model.predict(df[predictors]) # type: ignore
        return dict(df[['loan_id', 'prediction']].values)

    except Exception as e:
        raise CustomException(e)


def make_single_prediction(
    df: pd.DataFrame,
    model: BaseEnsemble ,
    predictors: list = config.PREDICTORS
) -> pd.DataFrame:
    """
    Run prediction on already preprocessed data.
    """
    try:
        if model is None:
            model = load_latest_model()

        df['prediction'] = model.predict(df[predictors]) # type: ignore
        df['prediction'] = df['prediction'].map({1: "loan given", 0: "loan refused"})
        return df[['loan_id', 'prediction']]
    except Exception as e:
        raise CustomException(e)

