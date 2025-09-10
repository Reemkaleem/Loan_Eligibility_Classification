from flask import Flask, render_template, request, jsonify
import pandas as pd
import datetime

from loan_eligibility.config import load_config as config
from loan_eligibility.utils.utils import get_deployed_model_path, load_pickle
from loan_eligibility.model.inference import make_single_prediction
from loan_eligibility.preprocess.preprocessing import preprocess_data
from loan_eligibility.logger import logging
from loan_eligibility.exception import CustomException

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")  # Form-based UI


@app.route("/predict/json", methods=["POST"])
def predict_json():
    try:
        input_data = request.get_json()
        if not input_data:
            return jsonify({"error": "No JSON data received"}), 400

        input_df = pd.DataFrame([input_data])
        if "loan_id" not in input_df.columns:
            return jsonify({"error": "Missing required field: loan_id"}), 400

        model_path = get_deployed_model_path()
        model = load_pickle(model_path)
        job_id = model_path.stem.split("_")[0]

        processed_df = preprocess_data(input_df, mode="inference", job_id="", ref_job_id=job_id, rescale=False)
        result_df = make_single_prediction(processed_df, model, predictors=config.PREDICTORS)
        return jsonify(result_df.iloc[0].to_dict())

    except CustomException as ce:
        logging.error(f"[API] Custom exception: {str(ce)}")
        return jsonify({"error": str(ce)}), 500
    except Exception as e:
        logging.error(f"[API] Unexpected error: {str(e)}")
        return jsonify({"error": "Unexpected server error"}), 500


@app.route("/predict", methods=["POST"])
def predict_form():
    try:
        # Get form data from HTML
        input_data = request.form.to_dict()
        input_data = {
            k: float(v) if k != "loan_id" and v.replace('.', '', 1).isdigit() else v
            for k, v in input_data.items()
        }
        input_df = pd.DataFrame([input_data])

        if "loan_id" not in input_df.columns:
            return render_template("index.html", error="Missing required field: loan_id")

        model_path = get_deployed_model_path()
        model = load_pickle(model_path)
        job_id = model_path.stem.split("_")[0]

        processed_df = preprocess_data(input_df, mode="inference", job_id="", ref_job_id=job_id, rescale=False)
        result_df = make_single_prediction(processed_df, model, predictors=config.PREDICTORS)
        prediction = result_df.iloc[0].to_dict()

        return render_template("index.html", prediction=prediction)

    except CustomException as ce:
        logging.error(f"[Form] Custom exception: {str(ce)}")
        return render_template("index.html", error=str(ce))
    except Exception as e:
        logging.error(f"[Form] Unexpected error: {str(e)}")
        return render_template("index.html", error="Unexpected error occurred.")


@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok", "datetime": str(datetime.datetime.now())})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5100, debug=True)
