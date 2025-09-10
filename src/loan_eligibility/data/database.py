# src/loan_eligibility/data/database.py

import os
import subprocess
import datetime
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import pandas as pd

from loan_eligibility.config import load_config as config
from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException
from loan_eligibility.utils.utils import generate_uuid, save_csv
import loan_eligibility.data.queries as queries

DB_URL=config.DB_URL
if not DB_URL:
    raise CustomException(Exception("SUPABASE_DB_URL not loaded from config."))
else:
    logging.info("SUPABASE DB URL loaded successfully config")

# === 2. Create SQLAlchemy engine ===
try:
    engine = create_engine(DB_URL)
    logging.info(f"[DB] Connected to Supabase instance.")
except Exception as e:
    raise CustomException(e)

# === 3. Run pg_restore or psql command to load SQL dump ===
def restore_sql_dump(sql_file_path: str):
    command = f'psql "{DB_URL}" -f "{sql_file_path}"'
    try:
        subprocess.run(command, shell=True, check=True)
        logging.info("SQL dump pushed to Supabase successfully.")
    except subprocess.CalledProcessError as e:
        logging.error("Failed to push SQL dump.")
        raise CustomException(e)

# === 4. Extract data from Supabase ===
def extract_data(start_date: datetime.date, end_date: datetime.date = datetime.date.today()) -> pd.DataFrame:
    assert start_date <= end_date, "start_date must be less than or equal to end_date"
    logging.info(f"Extracting data from Supabase from {start_date} to {end_date}")

    try:
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS customer;"))
            conn.execute(text(queries.CREATE_TEMP_TABLE_CUSTOMER))

            conn.execute(text("DROP TABLE IF EXISTS loan;"))
            conn.execute(text(queries.CREATE_TEMP_TABLE_LOAN.format(start_date=start_date, end_date=end_date)))

            conn.execute(text("DROP TABLE IF EXISTS credit;"))
            conn.execute(text(queries.CREATE_TEMP_TABLE_CREDIT))

            df = pd.read_sql(text(queries.GET_DATA), conn)
        return df

    except Exception as e:
        raise CustomException(e)

# === 5. Collect and store data into artifacts folder ===
def collect_data(start_date: datetime.date, end_date: datetime.date = datetime.date.today(), job_id: str = "None"):
    assert isinstance(start_date, datetime.date)
    assert isinstance(end_date, datetime.date)
    assert isinstance(job_id, str)
    assert start_date <= end_date

    df = extract_data(start_date, end_date)
    size = df.shape[0]
    # Build dynamic path: artifacts/data/raw/job_id_date.csv
    data_folder = config.PATH_DIR_DATA_RAW 
    data_folder.mkdir(parents=True, exist_ok=True)
    filename = data_folder / f"{job_id}_{start_date.strftime('%Y-%m-%d')}_{end_date.strftime('%Y-%m-%d')}.csv"

    save_csv(df, filename)
    return str(filename)

# === 6. Generate job ID and run ===
def run_data_collection():
    try:
        job_id = generate_uuid()
        start_date = datetime.date(2015, 1, 1)
        end_date = datetime.date(2015, 5, 31)

        logging.info(f"Generated Job ID: {job_id}")
        file_path = collect_data(start_date, end_date, job_id)
        logging.info(f"Data collected and saved to: {file_path}")

        return job_id, file_path

    except Exception as e:
        raise CustomException(e)
