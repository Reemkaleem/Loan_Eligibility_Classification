# 🏦 Loan Eligibility Prediction System  
An end-to-end Machine Learning pipeline that predicts whether a loan should be approved or rejected based on customer data.  

---

## ⚙️ Tech Stack  
- 🐍 Python 3.10+  
- 📊 scikit-learn, XGBoost, Random Forest  
- 🗄️ PostgreSQL (Supabase) + SQLAlchemy  
- 🌐 Flask (REST API)  
- 📉 Deepchecks (drift detection & monitoring)  
- 🐳 Docker (containerized deployment)  

---

## 🔧 Project Structure  

```text
📁 project-root/
│
├── data/               # Raw data (CSV/SQL dump)
├── notebook/           # EDA + model experimentation
├── src/loan_eligibility/
│   ├── config/         # Configs & paths
│   ├── data/           # Database integration
│   ├── model/          # Training & evaluation
│   ├── pipeline/       # End-to-end pipeline
│   ├── preprocess/     # Feature engineering & scaling
│   ├── reporting/      # Drift checks & reports
│   ├── utils/          # Helper functions
│   └── app.py          # Flask API
│
├── artifacts/          # Models, logs, reports
├── requirements.txt    # Dependencies
├── Dockerfile          # Container setup
└── README.md
```
---
# 🚀 Key Highlights
- ✨ Automated data preprocessing & feature engineering
- ✨ Multiple model training (Random Forest, XGBoost)
- ✨ Drift detection & monitoring for robust deployment
- ✨ REST API for real-time predictions
- ✨ Dockerized setup for portability
---
