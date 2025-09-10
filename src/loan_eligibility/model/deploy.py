import pandas as pd
from loan_eligibility.config import load_config as config
from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException
from loan_eligibility.utils.utils import save_json
from loan_eligibility.model.train import performance_report

def persist_deploy_report(job_id: str, model_name: str):
    """
    Save the deployment metadata pointing to the selected model and required artifacts.
    """
    try:
        report = {
        "job_id": job_id,
        "purpose_to_int": f"{job_id}_purpose_to_int_model.json",
        "missing_values": f"{job_id}_missing_values_model.pkl",
        "prediction_model": f"{model_name}.pkl",
        "train_report": f"{job_id}_train_report.json",

        }
        DEPLOY_REPORT_PATH = config.PATH_DIR_ARTIFACTS / "model" / "deploy_report.json"

        save_json(report, DEPLOY_REPORT_PATH)
        logging.info(f"[Deploy] Model deployment report saved for job ID: {job_id}")
    except Exception as e:
        logging.error("[Deploy] Failed to save deploy report.")
        raise CustomException(e)


def pick_model_and_deploy(job_id: str, models: list, df: pd.DataFrame, metric: str = "auc") -> str:
    """
    Select the best model from the list and mark it for deployment.
    """
    try:
        if not models:
            raise CustomException(Exception("[Deploy] No models provided for deployment."))

        if len(models) == 1:
            model_name = models[0]["model_name"]
            persist_deploy_report(job_id, model_name)
            return model_name

        best_score = 0
        selected_index = 0

        for i, m in enumerate(models):
            y_true = df[config.TARGET]
            y_pred = m["model"].predict(df[config.PREDICTORS])
            y_prob = m["model"].predict_proba(df[config.PREDICTORS])[:, 1]

            
            report = performance_report(y_true, y_pred, y_prob)

            if report[metric] > best_score:
                best_score = report[metric]
                selected_index = i

        selected_model = models[selected_index]["model_name"]
        persist_deploy_report(job_id, selected_model)
        return selected_model

    except Exception as e:
        logging.error("[Deploy] Failed to pick and deploy model.")
        raise CustomException(e)
