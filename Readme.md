🏦 Loan Eligibility Prediction System
An end-to-end ML pipeline that predicts whether a loan should be approved or rejected using customer data.

📊 Tech Stack
Python 3.10+

Flask (REST API)

PostgreSQL (Supabase)

SQLAlchemy (DB connection)

scikit-learn, XGBoost, RandomForest (modeling)

Deepchecks (drift & data quality)

Docker (containerization)

🔧 Project Structure
text
Copy code
project-root/
│
├── data/               ← Raw data (CSV / SQL dump)
├── notebook/           ← EDA + model experimentation
├── src/                ← Core source code
│   └── loan_eligibility/
│       ├── config/     ← Configs & paths
│       ├── data/       ← Database integration
│       ├── model/      ← Training & evaluation
│       ├── pipeline/   ← End-to-end pipeline script
│       ├── preprocess/ ← Feature engineering & scaling
│       ├── reporting/  ← Drift checks & reports
│       ├── utils/      ← Helper functions
│       └── app.py      ← Flask API
│
├── artifacts/          ← Models, logs, reports
├── requirements.txt    ← Dependencies
├── Dockerfile          ← Container setup
└── README.md


🚀 Key Highlights
Full data preprocessing + feature engineering

Random Forest & XGBoost model training

Drift detection for monitoring performance

REST API to serve predictions

Docker-ready deployment
