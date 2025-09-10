import re
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException
from loan_eligibility.config import load_config as config
from loan_eligibility.utils import utils

# Constants
cat_vars = list(map(str.lower, config.CAT_VARS))
num_vars = list(map(str.lower, config.NUM_VARS))
date_vars = list(map(str.lower, config.DATETIME_VARS))
exc_vars = list(map(str.lower, config.EXC_VARIABLES))
engineered_vars = {
    "categorical": ["application_year", "application_month", "application_week", "application_day", "application_season"],
    "numerical": ["current_credit_balance_ratio"],
    "date": ["application_date"]
}

MODEL_PATH = config.PATH_DIR_ARTIFACTS / "model"
MODEL_PATH.mkdir(parents=True, exist_ok=True)


def impute_missing_values(
    df: pd.DataFrame,
    method: str = "basic",
    mode: str = "",
    cat_vars: list = config.CAT_VARS,
    num_vars: list = config.NUM_VARS,
    job_id: str = ""
) -> pd.DataFrame:
    """
    Impute missing values for training or inference mode.
    Saves or loads imputation model based on the mode.
    """
    try:
        assert mode in ("training", "inference"), f"Invalid mode: {mode}"
        assert method in ["basic", "advanced"], f"Invalid method: {method}"

        model_file = MODEL_PATH / f"{job_id}_missing_values_model.pkl"

        if mode == "training":
            model = {
                "method": method,
                "imputes": {}
            }

            for col in df.columns:
                logging.info(f"[Imputer] Processing column: {col}")
                model["imputes"][col] = {}

                if method == "basic":
                    if col in set(cat_vars + engineered_vars["categorical"]):
                        model["imputes"][col]["mode"] = df[col].mode(dropna=True)[0]
                    elif col in set(num_vars + engineered_vars["numerical"]):
                        model["imputes"][col]["mean"] = df[col].mean()
                    elif col in set(config.DATETIME_VARS + engineered_vars["date"]):
                        model["imputes"][col]["mode"] = df[col].mode(dropna=True)[0]
                    elif col in ["loan_id", "customer_id", "loan_status"] + config.EXC_VARIABLES:
                        continue
                    else:
                        raise ValueError(f"{col} is not a valid imputable variable.")
                elif method == "advanced":
                    raise NotImplementedError("Advanced imputation not implemented yet.")

            with open(model_file, "wb") as f:
                pickle.dump(model, f)
            logging.info(f"[Imputer] Missing value model saved to {model_file}")

            # Recursive call to apply imputation using saved model
            return impute_missing_values(df, method=method, mode="inference", cat_vars=cat_vars, num_vars=num_vars, job_id=job_id)

        else:  # Inference mode
            with open(model_file, "rb") as f:
                model = pickle.load(f)

            cols = df.columns[df.isnull().any()]
            for col in cols:
                if col in model["imputes"]:
                    impute_val = model["imputes"][col].get("mean") or model["imputes"][col].get("mode")
                    df[col] = df[col].fillna(impute_val)
                    logging.info(f"[Imputer] Imputed column '{col}' with {impute_val}")
                elif col in ["loan_id", "customer_id", "loan_status"] + config.EXC_VARIABLES:
                    continue
                else:
                    raise ValueError(f"[ERROR] {col} is not found in the saved imputation model.")

        return df

    except Exception as e:
        logging.error("Error occurred in impute_missing_values()")
        raise CustomException(e)

def enforce_numeric_to_float(x: str) -> float:
    """
    Clean and convert stringified numeric input to float.
    Non-numeric entries are converted to NaN.
    """
    try:
        return float(re.sub(r"[^0-9.]", "", str(x)))
    except ValueError:
        if str(x).strip().lower() in ("nan", "", "null", "none"):
            # Skip log for known missing patterns
            return np.nan  # type: ignore
        logging.warning(f"[Datatype] Could not convert '{x}' to float. Setting as np.nan.")
        return np.nan  # type: ignore
    
def enforce_datatypes_on_variables(df: pd.DataFrame, cat_vars: list = [], num_vars: list = []) -> pd.DataFrame:
    """
    Enforce correct datatypes: datetime for date cols, float for numerics, str for categoricals.
    """
    try:
        if "application_time" in df.columns:
            df["application_time"] = pd.to_datetime(df["application_time"], errors="coerce")
            logging.info("[Datatype] 'application_time' converted to datetime.")
        else:
            logging.warning("[Datatype] 'application_time' column not found. Skipping datetime conversion.")

        for var in num_vars:
            if var in df.columns:
                df[var] = df[var].apply(enforce_numeric_to_float)
                logging.info(f"[Datatype] Converted numeric column '{var}' to float.")
            else:
                logging.warning(f"[Datatype] Numeric column '{var}' not found in DataFrame.")

        for var in cat_vars:
            if var in df.columns:
                df.loc[:,var] = df[var].astype(str)
                logging.info(f"[Datatype] Converted categorical column '{var}' to string.")
            else:
                logging.warning(f"[Datatype] Categorical column '{var}' not found in DataFrame.")

        return df

    except Exception as e:
        logging.error("Error in enforce_datatypes_on_variables()")
        raise CustomException(e)



def categorize_years_in_current_job(x: str) -> int:
    """
    Categorize 'years_in_current_job' into integer values.

    Args:
        x (str): Original string like '3 years', '< 1 year', '10+ years'

    Returns:
        int: Mapped integer value (0 to 11), np.nan if invalid
    """
    try:
        x = str(x).strip()
        if x == '< 1 year':
            return 0
        if re.match(r'\d+ year[s]?', x):
            return int(re.sub(r"[^0-9]", "", x))
        if x == '10+ years':
            return 11
        return np.nan # type: ignore
    except Exception as e:
        logging.warning(f"[Categorize] Failed to categorize job years for value: {x}")
        return np.nan # type: ignore


def term_to_int(x: str) -> int:
    """
    Convert loan term into binary encoding.

    Args:
        x (str): Either "short term" or "long term"

    Returns:
        int: 0 for short, 1 for long, np.nan for unknown
    """
    x = str(x).lower().strip()
    if x == "short term":
        return 0
    if x == "long term":
        return 1
    return np.nan # type: ignore


def home_ownership_to_int(x: str) -> int:
    """
    Encode home ownership types into numeric categories.

    Args:
        x (str): "rent", "mortgage", or "own"

    Returns:
        int: 0 = rent, 1 = mortgage, 2 = own, np.nan otherwise
    """
    x = str(x).lower().strip()
    if x == "rent":
        return 0
    elif "mortgage" in x:
        return 1
    elif "own" in x:
        return 2
    return np.nan # type: ignore


def train_purpose_to_int_model(x: pd.Series, method: str, job_id: str = "") -> dict:
    """
    Train and save a mapping from 'purpose' strings to numeric encoding.

    Args:
        x (pd.Series): Purpose column
        method (str): Encoding method - "ranking", "weighted ranking", or "relative ranking"
        job_id (str): Job ID for naming saved model file

    Returns:
        dict: Dictionary mapping purpose strings to numeric encodings
    """
    try:
        assert method in ["ranking", "weighted ranking", "relative ranking"], \
            f"Invalid method: {method}. Must be one of ['ranking', 'weighted ranking', 'relative ranking']"

        val_counts = x.value_counts()
        model: dict = {}

        if method == "ranking":
            uniq_vals = sorted(val_counts.unique())
            val_to_int = dict(zip(uniq_vals, range(1, len(uniq_vals) + 1)))
            model = val_counts.apply(lambda val: val_to_int[val]).to_dict()
        elif method == "relative ranking":
            model = (val_counts / val_counts.max()).to_dict()
        elif method == "weighted ranking":
            model = (val_counts / val_counts.sum()).to_dict()

        if not model:
            raise CustomException(Exception("Purpose encoding model could not be created (empty result)."))

        model_path = MODEL_PATH / f"{job_id}_purpose_to_int_model.json"
        utils.save_json(model, model_path)
        logging.info(f"[Purpose] Model saved to: {model_path}")

        return model

    except Exception as e:
        logging.error("Failed to train purpose-to-int model.")
        raise CustomException(e)


def purpose_to_int(x: pd.Series, mode: str, method: str = "", model: dict = {}, job_id: str = "") -> pd.Series:
    """
    Convert the 'purpose' column into numeric values using a predefined model.

    Args:
        x (pd.Series): Series of purposes
        mode (str): "training" or "inference"
        method (str): Encoding method used in training
        model (dict, optional): Pre-loaded mapping model
        job_id (str): Job ID for saving/loading model

    Returns:
        pd.Series: Encoded numeric values
    """
    try:
        if model is None:
            logging.info(f"[Purpose] No model provided. Switching to training mode.")
            mode = "training"

        if mode == "training":
            model = train_purpose_to_int_model(x, method, job_id=job_id)
        else:
            model = utils.load_json(MODEL_PATH / f"{job_id}_purpose_to_int_model.json")

        logging.info(f"[Purpose] Encoding purpose with mode={mode}, method={method}")
        return x.apply(lambda val: model.get(val, 0))

    except Exception as e:
        logging.error("Error occurred in purpose_to_int()")
        raise CustomException(e)


def loan_status_to_int(x: str) -> int:
    """
    Convert 'loan_status' from string to integer.

    Args:
        x (str): Either "loan given" or "loan refused"

    Returns:
        int: 1 for given, 0 for refused, np.nan for invalid
    """
    try:
        if isinstance(x, int):
            return x
        x = str(x).strip().lower()
        if x == "loan refused":
            return 0
        elif x == "loan given":
            return 1
        else:
            raise ValueError(f"Invalid loan_status value: {x}")
    except Exception as e:
        logging.warning(f"[LoanStatus] Could not convert {x} to int.")
        return np.nan # type: ignore


def encode_categorical_variables(df: pd.DataFrame, mode: str = "training", purpose_encode_method: str = "ranking", job_id: str = "") -> pd.DataFrame:
    """
    Apply all categorical encodings to a DataFrame.

    Args:
        df (pd.DataFrame): Input data
        mode (str): "training" or "inference"
        purpose_encode_method (str): Purpose encoding strategy
        job_id (str): Job identifier

    Returns:
        pd.DataFrame: Transformed DataFrame with categorical columns encoded
    """
    try:
        assert mode in ("training", "inference")
        assert isinstance(job_id, str)

        for col in config.CAT_VARS:
            if col not in df.columns:
                raise CustomException(Exception(f"Missing categorical column: {col}"))
            df.loc[:,col] = df[col].astype(str).str.lower()

        df["term"] = df["term"].apply(term_to_int)
        df["home_ownership"] = df["home_ownership"].apply(home_ownership_to_int)
        df["years_in_current_job"] = df["years_in_current_job"].apply(categorize_years_in_current_job)

        if config.TARGET.lower() in df.columns:
            df[config.TARGET.lower()] = df[config.TARGET.lower()].apply(loan_status_to_int)

        df["purpose"] = purpose_to_int(df["purpose"], mode=mode, method=purpose_encode_method, job_id=job_id)

        logging.info(f"[Categorical] Categorical variables encoded for mode: {mode}")
        return df

    except Exception as e:
        logging.error("Error occurred in encode_categorical_variables()")
        raise CustomException(e)


def month_to_season(month: int) -> int:
    """
    Convert a month to a season identifier.

    Args:
        month (int): Month number (1 to 12)

    Returns:
        int: Season (1=spring, 2=summer, 3=monsoon, 4=winter), np.nan if invalid
    """
    try:
        if month in [1, 2, 3]:
            return 1
        elif month in [4, 5, 6]:
            return 2
        elif month in [7, 8, 9]:
            return 3
        elif month in [10, 11, 12]:
            return 4
        else:
            logging.warning(f"[Feature] Invalid month value for season mapping: {month}")
            return np.nan # type: ignore
    except Exception as e:
        logging.error("Error in month_to_season()")
        raise CustomException(e)


def engineer_variables(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer new datetime and ratio features from 'application_time' and credit columns.

    Args:
        df (pd.DataFrame): Input DataFrame with raw columns

    Returns:
        pd.DataFrame: DataFrame with new engineered features
    """
    try:
        if "application_time" not in df.columns:
            raise CustomException(Exception("'application_time' column is missing in the input DataFrame."))

        df["application_date"] = df["application_time"].dt.date
        df["application_year"] = df["application_time"].dt.year
        df["application_month"] = df["application_time"].dt.month
        df["application_week"] = df["application_time"].dt.isocalendar().week
        df["application_day"] = df["application_time"].dt.day
        df["application_season"] = df["application_month"].apply(month_to_season)

        if "current_credit_balance" in df.columns and "current_loan_amount" in df.columns:
            df["current_credit_balance_ratio"] = (
                df["current_credit_balance"] / df["current_loan_amount"]
            ).replace([np.inf, -np.inf], 0).fillna(0.0)
        else:
            df["current_credit_balance_ratio"] = 0.0
            logging.warning("[Feature] One or both columns 'current_credit_balance' or 'current_loan_amount' not found. Defaulting ratio to 0.")

        logging.info("[Feature] Successfully engineered features from application_time and credit columns.")
        return df

    except Exception as e:
        logging.error("Error in engineer_variables()")
        raise CustomException(e)


def rescale_data(
    df: pd.DataFrame,
    method: str = 'standardize',
    mode: str = 'training',
    columns: list = [],
    job_id: str = ""
) -> pd.DataFrame:
    """
    Rescale selected numeric columns using StandardScaler or MinMaxScaler.

    Args:
        df (pd.DataFrame): DataFrame to process
        method (str): "standardize" or "minmax"
        mode (str): "training" or "inference"
        columns (list): List of column names to scale
        job_id (str): Job identifier for saving/loading scaler

    Returns:
        pd.DataFrame: DataFrame with scaled features appended
    """
    try:
        assert method in ('standardize', 'minmax'), f"{method} is not a valid method (standardize, minmax)"
        assert mode in ('training', 'inference'), f"{mode} is not a valid mode (training, inference)"
        for col in columns:
            if col not in df.columns:
                raise CustomException(Exception(f"Column '{col}' not found in DataFrame."))

        scaler_file = MODEL_PATH / f"{job_id}_numerical_scaler.pkl"
        scaled_col_names = [f"{method}_{col}" for col in columns]

        if mode == 'training':
            scaler = StandardScaler() if method == 'standardize' else MinMaxScaler()
            scaler.fit(df[columns])

            model = {
                'scaler': scaler,
                'method': method
            }

            utils.save_pickle(model, scaler_file)
            logging.info(f"[Scaler] Saved scaler model to {scaler_file}")

            df.loc[:,scaled_col_names] = scaler.transform(df[columns])
            logging.info(f"[Scaler] Applied {method} scaling to training data.")
            return df

        else:  # inference
            model = utils.load_pickle(scaler_file)
            scaler = model['scaler']
            method = model['method']

            for col in columns:
                try:
                    df.loc[:,col] = df[col].astype(float)
                except Exception as e:
                    logging.warning(f"[Scaler] Could not convert column '{col}' to float. Skipping.")

            df.loc[:,scaled_col_names] = scaler.transform(df[columns])
            logging.info(f"[Scaler] Applied {method} scaling to inference data.")
            return df

    except Exception as e:
        logging.error("Error occurred in rescale_data()")
        raise CustomException(e)
    

def split_train_test(df: pd.DataFrame, test_size: float, method: str = 'time based') -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset into training and test sets either randomly or based on time.

    Args:
        df (pd.DataFrame): Input dataset.
        test_size (float): Fraction of the dataset to use as test data.
        method (str): Splitting method, either "random" or "time based".

    Returns:
        Tuple of (train_df, test_df).
    """
    try:
        assert 0.0 < test_size < 1.0, "test_size must be between 0 and 1"
        assert "application_date" in df.columns, "Missing 'application_date' column for time-based split"

        if method == 'random':
            df_shuffled = df.sample(frac=1, random_state=config.RANDOM_SEED)
            split_idx = int(len(df) * test_size)
            train_df = df_shuffled.iloc[:-split_idx]
            test_df = df_shuffled.iloc[-split_idx:]
            logging.info(f"[Split] Random split with {len(train_df)} train and {len(test_df)} test records.")
            return train_df, test_df

        elif method == 'time based':
            unique_dates = sorted(df["application_date"].unique())
            cutoff_idx = int(len(unique_dates) * (1 - test_size))
            train_dates = unique_dates[:cutoff_idx]
            test_dates = unique_dates[cutoff_idx:]

            train_df = df[df["application_date"].isin(train_dates)]
            test_df = df[df["application_date"].isin(test_dates)]

            logging.info(f"[Split] Time-based split with {len(train_df)} train and {len(test_df)} test records.")
            return train_df, test_df

        else:
            raise ValueError(f"{method} is not a valid method (expected 'random' or 'time based').")

    except Exception as e:
        logging.error("Error occurred in split_train_test()")
        raise CustomException(e)

def preprocess_data(
    df: pd.DataFrame,
    mode: str,
    job_id: str = "",
    rescale: bool = False,
    ref_job_id: str = ""
) -> pd.DataFrame:
    """
    Preprocess the raw dataset for model training or inference.

    Args:
        df (pd.DataFrame): Input DataFrame.
        mode (str): Either "training" or "inference".
        job_id (str): Job identifier for saving artifacts.
        rescale (bool): Whether to apply rescaling.
        ref_job_id (str): Job ID to use for loading saved models in inference.

    Returns:
        pd.DataFrame: Final preprocessed DataFrame.
    """
    try:
        assert mode in ('training', 'inference'), "mode must be 'training' or 'inference'"
        job_id = job_id or utils.generate_uuid()

        df.columns = list(map(str.lower, df.columns))
        initial_size = df.shape[0]

        if mode == 'training':
            assert config.TARGET in df.columns, f"Missing target column: {config.TARGET}"
            df = df[df["customer_id"].notnull() & df["loan_id"].notnull() & df["loan_status"].notnull()]
            df["loan_status"] = df["loan_status"].str.lower()
        else:
            df = df[df["customer_id"].notnull() & df["loan_id"].notnull()]

        dropped_rows = initial_size - df.shape[0]
        if dropped_rows > 0:
            logging.warning(f"[Preprocess] Dropped {dropped_rows} rows due to missing key fields.")

        df = enforce_datatypes_on_variables(df, cat_vars=config.CAT_VARS, num_vars=config.NUM_VARS)
        df = engineer_variables(df)

        if mode == 'training':
            train_df, test_df = split_train_test(df, config.TEST_SPLIT_SIZE, method=config.SPLIT_METHOD)

            train_df = encode_categorical_variables(train_df, mode="training", purpose_encode_method=config.PURPOSE_ENCODING_METHOD, job_id=job_id)
            train_df = impute_missing_values(train_df, method="basic", mode="training", job_id=job_id)

            if rescale:
                train_df = rescale_data(train_df, method=config.RESCALE_METHOD, mode="training", columns=config.NUM_VARS + ["current_credit_balance_ratio"], job_id=job_id)

            train_path = config.PATH_DIR_DATA_PROCESSED/ f"{job_id}_training.csv"
            utils.save_csv(train_df, train_path)
            logging.info(f"[Preprocess] Saved training data to {train_path}")

            # Recursively preprocess test data using same model
            return preprocess_data(test_df, mode="inference", job_id=job_id, ref_job_id=job_id)

        else:  # inference mode
            test_df = encode_categorical_variables(df, mode="inference", purpose_encode_method=config.PURPOSE_ENCODING_METHOD, job_id=ref_job_id)
            test_df = impute_missing_values(test_df, method="basic", mode="inference", job_id=ref_job_id)

            if rescale:
                test_df = rescale_data(test_df, method=config.RESCALE_METHOD, mode="inference", columns=config.NUM_VARS + ["current_credit_balance_ratio"], job_id=ref_job_id)

            test_path = config.PATH_DIR_DATA_PROCESSED / f"{job_id}_inference.csv"
            utils.save_csv(test_df, test_path)
            logging.info(f"[Preprocess] Saved inference data to {test_path}")

            return test_df

    except Exception as e:
        logging.error("Error occurred during data preprocessing.")
        raise CustomException(e)
