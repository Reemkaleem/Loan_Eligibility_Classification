import traceback
import pandas as pd
from pathlib import Path
from sklearn.ensemble import BaseEnsemble
from deepchecks.tabular import Dataset, Suite
from deepchecks.tabular.checks import (
    DataDuplicates, ConflictingLabels, FeatureLabelCorrelation, OutlierSampleDetection,
    NewLabelTrainTest, WholeDatasetDrift, FeatureLabelCorrelationChange,
    TrainTestFeatureDrift, TrainTestLabelDrift, RocReport, TrainTestPredictionDrift
)

from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException
from loan_eligibility.config import load_config as config
from loan_eligibility.utils.utils import save_html_report


def check_data_quality(df: pd.DataFrame, predictors: list, target: str, job_id: str) -> dict:
    """
    Perform data quality checks using Deepchecks.
    Saves report and returns whether retraining is needed.
    """
    try:
        features = [col for col in predictors if col in df.columns]
        cat_features = [col for col in config.CAT_VARS if col in df.columns]

        dataset = Dataset(
            df,
            label=target,
            features=features,
            cat_features=cat_features,
            datetime_name=config.DATETIME_VARS[0]
        )

        suite = Suite("data quality",
            DataDuplicates().add_condition_ratio_less_or_equal(0.3),
            ConflictingLabels().add_condition_ratio_of_conflicting_labels_less_or_equal(0),
            FeatureLabelCorrelation().add_condition_feature_pps_less_than(0.9),
            OutlierSampleDetection(outlier_score_threshold=0.7).add_condition_outlier_ratio_less_or_equal(0.1)
        )

        result = suite.run(dataset)
        report_path = config.PATH_DIR_REPORTS / f"{job_id}_data_quality_report.html"
        save_html_report(result, Path(report_path))

        logging.info(f"[Drift] Data quality report saved at {report_path}")
        return {"report": result, "retrain": result.passed()}

    except Exception as e:
        logging.warning(f"[Drift] Data quality check failed: {traceback.format_exc()}")
        raise CustomException(e)


def check_data_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame, predictors: list, target: str, job_id: str) -> dict:
    """
    Compare historical and current data to detect drift.
    """
    try:
        ref_features = [col for col in predictors if col in ref_df.columns]
        cur_features = [col for col in predictors if col in cur_df.columns]
        ref_cat_features = [col for col in config.CAT_VARS if col in ref_df.columns]
        cur_cat_features = [col for col in config.CAT_VARS if col in cur_df.columns]
        
        ref_dataset = Dataset(ref_df,  label=target,
            features=ref_features,
            cat_features=ref_cat_features,
            datetime_name=config.DATETIME_VARS[0])
        cur_dataset = Dataset(cur_df,  label=target,
            features=cur_features,
            cat_features=cur_cat_features,
            datetime_name=config.DATETIME_VARS[0])

        suite = Suite("data drift",
            NewLabelTrainTest(),
            WholeDatasetDrift().add_condition_overall_drift_value_less_than(0.2),
            FeatureLabelCorrelationChange().add_condition_feature_pps_difference_less_than(0.2),
            TrainTestFeatureDrift().add_condition_drift_score_less_than(0.1),
            TrainTestLabelDrift().add_condition_drift_score_less_than(0.1)
        )

        result = suite.run(ref_dataset, cur_dataset)
        report_path = config.PATH_DIR_REPORTS / f"{job_id}_data_drift_report.html"

        save_html_report(result, Path(report_path))
        logging.info(f"[Drift] Data drift report saved at {report_path}")

        retrain_needed = len(result.get_not_passed_checks()) > 0
        return {"report": result, "retrain": retrain_needed}

    except Exception as e:
        logging.warning(f"[Drift] Data drift check failed: {traceback.format_exc()}")
        raise CustomException(e)


def check_model_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    model: BaseEnsemble,
    predictors: list,
    target: str,
    job_id: str
) -> dict:
    """
    Evaluate whether the same model performs differently on current vs past data.
    """
    try:
        class SimpleWrappedModel:
            def __init__(self, model):
                self.model = model

            def predict(self, X):
                return self.model.predict(X)

            def predict_proba(self, X):
                return self.model.predict_proba(X)

        wrapped_model = SimpleWrappedModel(model)

        ref_features = [col for col in predictors if col in ref_df.columns]
        cur_features = [col for col in predictors if col in cur_df.columns]
        ref_cat_features = [col for col in config.CAT_VARS if col in ref_df.columns]
        cur_cat_features = [col for col in config.CAT_VARS if col in cur_df.columns]
        ref_dataset = Dataset(ref_df, label=target, features=ref_features, cat_features=ref_cat_features, datetime_name=config.DATETIME_VARS[0])
        cur_dataset = Dataset(cur_df, label=target, features=cur_features, cat_features=cur_cat_features, datetime_name=config.DATETIME_VARS[0])

        suite = Suite("model drift",
            RocReport().add_condition_auc_greater_than(0.7),
            TrainTestPredictionDrift()
        )
        result = suite.run(ref_dataset, cur_dataset, wrapped_model)
        report_path = config.PATH_DIR_REPORTS / f"{job_id}_model_drift_report.html"
        save_html_report(result, Path(report_path))

        logging.info(f"[Drift] Model drift report saved at {report_path}")

        retrain_needed = len(result.get_not_passed_checks()) > 0
        return {"report": result, "retrain": retrain_needed}

    except Exception as e:
        logging.warning(f"[Drift] Model drift check failed: {traceback.format_exc()}")
        raise CustomException(e)
