import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from loan_eligibility.utils import utils
from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException
from loan_eligibility.config import load_config as config
from pathlib import Path

def performance_report(y_true, y_pred, y_prob):
    try:
        return {
            "dataset_size": len(y_true),
            "positive_rate": y_true.sum() / len(y_true),
            "accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "auc": roc_auc_score(y_true, y_prob)
        }
    except Exception as e:
        logging.error("Failed to generate performance report.")
        raise CustomException(e)


def select_model(report_df, metric="auc", model_names=["rf", "gb"], perf_thresh=0.6, degradation_thresh=0.15):
    try:
        selected = []
        for model in model_names:
            train_score = report_df.loc[metric, f"{model}_train"]
            test_score = report_df.loc[metric, f"{model}_test"]
            if train_score >= perf_thresh and abs(train_score - test_score) <= degradation_thresh:
                selected.append((model, abs(train_score - test_score)))
        if not selected:
            raise CustomException(Exception("No model passed performance/degradation threshold."))
        return min(selected, key=lambda x: x[1])[0]
    except Exception as e:
        logging.error("Model selection failed.")
        raise CustomException(e)


def train_model(  train_path: str | Path = "",test_path: str | Path = "", job_id: str = "", rescale: bool = False) -> dict:
    try:
        logging.info("[Train] Starting model training...")

        # Handle blank string defaults
        if not train_path:
            train_path = config.PATH_DIR_DATA_PROCESSED / f"{job_id}_training.csv"
        if not test_path:
            test_path = config.PATH_DIR_DATA_PROCESSED / f"{job_id}_inference.csv"


        train_df = utils.load_csv(train_path)
        test_df = utils.load_csv(test_path)

        utils.check_dataset_sanity(train_df)
        utils.check_dataset_sanity(test_df)

        predictors = config.PREDICTORS
        target = config.TARGET.lower()

        if rescale:
            for col in predictors:
                scaled_col = f"{config.RESCALE_METHOD}_{col}"
                if scaled_col in train_df.columns:
                    train_df[col] = train_df[scaled_col]
                if scaled_col in test_df.columns:
                    test_df[col] = test_df[scaled_col]

        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=config.RANDOM_SEED)
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=10, random_state=config.RANDOM_SEED)

        models = {"rf": rf, "gb": gb}
        report = {}

        for name, model in models.items():
            logging.info(f"[Train] Training model: {name}")
            model.fit(train_df[predictors], train_df[target])

            y_train_pred = model.predict(train_df[predictors])
            y_train_prob = model.predict_proba(train_df[predictors])[:, 1]
            y_test_pred = model.predict(test_df[predictors])
            y_test_prob = model.predict_proba(test_df[predictors])[:, 1]

            report[f"{name}_train"] = performance_report(train_df[target], y_train_pred, y_train_prob)
            report[f"{name}_test"] = performance_report(test_df[target], y_test_pred, y_test_prob)

            utils.save_pickle(model, config.PATH_DIR_ARTIFACTS / "model" / f"{job_id}_{name}.pkl")

        report_df = pd.DataFrame(report).round(4)
        selected_model = select_model(report_df, metric=config.MODEL_PERFORMANCE_METRIC,
                                       model_names=list(models.keys()),
                                       perf_thresh=config.MODEL_PERFORMANCE_THRESHOLD,
                                       degradation_thresh=config.MODEL_DEGRADATION_THRESHOLD)

        report["final_model"] = selected_model
        utils.save_json(report, config.PATH_DIR_ARTIFACTS / "model" / f"{job_id}_train_report.json")

        logging.info(f"[Train] Training complete. Final selected model: {selected_model}")
        return report

    except Exception as e:
        logging.error("Training pipeline failed.")
        raise CustomException(e)
