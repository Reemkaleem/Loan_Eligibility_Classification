import datetime
import pandas as pd
from datetime import date
from loan_eligibility.utils import utils
from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException
from loan_eligibility.data.database import collect_data
from loan_eligibility.preprocess.preprocessing import preprocess_data
from loan_eligibility.model.train import train_model
from loan_eligibility.config import load_config as config
from loan_eligibility.model.evaluate import evaluate_model
from loan_eligibility.model.deploy import pick_model_and_deploy
from loan_eligibility.reporting.drifts import (
    check_data_quality,
    check_data_drift,
    check_model_drift
)


class LoanPipeline:
    def __init__(self):
        self.job_id = utils.generate_uuid()
        self.start_date = datetime.date(2015, 1, 1)
        self.end_date = datetime.date(2015, 5, 31)
        self.data_file_path = ""
        self.raw_df = pd.DataFrame()

    def load_data(self):
        try:
            logging.info(f"[Pipeline] Starting data load for Job ID: {self.job_id}")
            self.data_file_path = collect_data(self.start_date, self.end_date, self.job_id)
            logging.info(f"[Pipeline] Data loaded at: {self.data_file_path}")
        except Exception as e:
            raise CustomException(e)

    def preprocess(self):
        try:
            logging.info(f"[Pipeline] Starting preprocessing for Job ID: {self.job_id}")
            self.raw_df = pd.read_csv(self.data_file_path)
            preprocess_data(
                df=self.raw_df,
                mode="training",
                job_id=self.job_id,
                rescale=True
            )
            logging.info(f"[Pipeline] Preprocessing completed for Job ID: {self.job_id}")
        except Exception as e:
            raise CustomException(e)

    def train_model(self):
        try:
            logging.info(f"[Pipeline] Starting training for Job ID: {self.job_id}")
            train_model(job_id=self.job_id)
            logging.info(f"[Pipeline] Training completed for Job ID: {self.job_id}")
        except Exception as e:
            logging.error("[Pipeline] Training failed.")
            raise CustomException(e)

    def check_drift(self):
        """
            uncomment and run this to observe drifts. Note: adjust thresholds also in drifts.py 
            # Reference job 2 (drift expected)
            job_id2 = utils.generate_uuid()
            path2 = collect_data(start_date=date(2015, 6, 1), end_date=date(2015, 12, 31), job_id=job_id2)
            df2 = utils.load_csv(path2)
            pdf2=preprocess_data(df=df2, mode="inference", job_id=job_id2, rescale=False, ref_job_id=base_jobid)
            dq_chk2 = check_data_quality(df2, config.PREDICTORS, config.TARGET, job_id2)
            check_data_drift(df2, base_df, config.PREDICTORS, config.TARGET, job_id2)
            check_data_drift(pdf2, processed_base_df, config.PREDICTORS, config.TARGET, job_id2+"_b")
            check_model_drift(pdf2, processed_base_df, pred_model, config.PREDICTORS, config.TARGET, job_id2)


        """
        try:
            # Current run
            base_jobid = self.job_id
            base_df = self.raw_df  # Already loaded in previous steps

            # Reference job 1 (no drift expected)
            job_id1 = utils.generate_uuid()
            path1 = collect_data(start_date=date(2015, 1, 1), end_date=date(2015, 5, 31), job_id=job_id1)
            df1 = utils.load_csv(path1)
            pdf1=preprocess_data(df=df1, mode="inference", job_id=job_id1, rescale=False, ref_job_id=base_jobid)
            # Data Quality Reports
            dq_chk1 = check_data_quality(df1, config.PREDICTORS, config.TARGET, job_id1)
            dq_chk3 = check_data_quality(base_df, config.PREDICTORS, config.TARGET, base_jobid)
            processed_base_df = utils.load_csv(config.PATH_DIR_DATA_PROCESSED/f"{base_jobid}_inference.csv")
            pred_model = utils.load_pickle(config.PATH_DIR_ARTIFACTS / "model" / f"{base_jobid}_rf.pkl")
            # Data Drift
            check_data_drift(df1, base_df, config.PREDICTORS, config.TARGET, job_id1) #drift raw data
            check_data_drift(pdf1, processed_base_df, config.PREDICTORS, config.TARGET, job_id1+"_b") # data drift preprocessed data
            # Model Drift
            check_model_drift(pdf1, processed_base_df, pred_model, config.PREDICTORS, config.TARGET, job_id1)
            
            logging.info(f"[Pipeline] All drift checks completed for current job ID: {base_jobid}")

        except Exception as e:
            logging.error("[Pipeline] Drift checks failed.")
            raise CustomException(e)
    
    def deploy_model(self):
        """
        Deploy the best model based on inference data after training.
        """
        try:
            logging.info(f"[Pipeline] Starting deployment for Job ID: {self.job_id}")
            # Load the inference data
            inference_df = utils.load_csv(config.PATH_DIR_DATA_PROCESSED / f"{self.job_id}_inference.csv")
            # Load both trained models
            models = [
                {
                    "model_name": f"{self.job_id}_{model_type}",
                    "model": utils.load_pickle(config.PATH_DIR_ARTIFACTS / "model" / f"{self.job_id}_{model_type}.pkl")
                }
                for model_type in ["rf", "gb"]
            ]       
            selected_model = pick_model_and_deploy(job_id=self.job_id, models=models, df=inference_df)

            logging.info(f"[Pipeline] Deployment completed. Deployed model: {selected_model}")
        except Exception as e:
            logging.error("[Pipeline] Deployment failed.")
            raise CustomException(e)


    def run(self):
        try:
            self.load_data()
            self.preprocess()
            self.train_model()
            evaluate_model(self.job_id)
            self.check_drift()
            self.deploy_model()
        except Exception as e:
            logging.error("[Pipeline] Run failed.")
            raise CustomException(e)


if __name__ == "__main__":
    pipeline = LoanPipeline()
    pipeline.run()




