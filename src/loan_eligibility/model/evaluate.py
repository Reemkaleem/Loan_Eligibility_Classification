# src/loan_eligibility/evaluate/evaluation.py

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from loan_eligibility.utils import utils
from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException
from loan_eligibility.config import load_config as config
from pathlib import Path

def performance_report(y_true, y_pred, y_prob):
    return {
        "dataset_size": len(y_true),
        "positive_rate": y_true.sum() / len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_prob)
    }

def evaluate_model(job_id: str):
    try:
        logging.info(f"[Evaluate] Starting evaluation for Job ID: {job_id}")
        df = utils.load_csv(config.PATH_DIR_DATA_PROCESSED / f"{job_id}_inference.csv")
        predictors = config.PREDICTORS
        target = config.TARGET.lower()

        results = {}

        for model_type in ["rf", "gb"]:
            model_path = config.PATH_DIR_ARTIFACTS / "model" / f"{job_id}_{model_type}.pkl"
            model = utils.load_pickle(model_path)

            y_true = df[target]
            y_pred = model.predict(df[predictors])
            y_prob = model.predict_proba(df[predictors])[:, 1]

            results[model_type] = performance_report(y_true, y_pred, y_prob)

        report_path = config.PATH_DIR_ARTIFACTS / "evaluation" / f"{job_id}_eval_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        utils.save_json(results, report_path)

        logging.info(f"[Evaluate] Evaluation completed. Results saved at: {report_path}")
        return results

    except Exception as e:
        logging.error("[Evaluate] Evaluation failed.")
        raise CustomException(e)
