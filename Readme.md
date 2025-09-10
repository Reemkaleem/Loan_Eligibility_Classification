
# 🏦 Loan Eligibility Prediction System

A production-ready, end-to-end Machine Learning pipeline that predicts whether a loan should be **given or refused** based on customer data. It includes **data ingestion**, **preprocessing**, **model training**, **evaluation**, **drift monitoring**, **Flask-based API**, and **Docker deployment**.

---

## 📌 Table of Contents

* [🔧 Project Structure](#-project-structure)
* [⚙️ Features](#️-features)
* [📊 Tech Stack](#-tech-stack)
* [🚀 Getting Started](#-getting-started)
* [📂 Folder Descriptions](#-folder-descriptions)
* [📦 Docker Support](#-docker-support)
* [📈 Model Performance](#-model-performance)
* [📬 API Usage](#-api-usage)
* [🧪 Testing Notebook](#-testing-notebook)

---

## 🔧 Project Structure

```text
📁 project-root/
│
├── data/                         ← Contains raw CSVs and SQL dumps
│   └── data.csv
│
├── notebook/                     ← Interactive EDA + training notebook
│   └── notebook.ipynb
│
├── src/
│   └── loan_eligibility/
│       ├── config/              ← Paths, constants, credentials loader
│       ├── data/                ← Supabase connection + data fetch
│       ├── exception/           ← Custom exception handling
│       ├── logger/              ← Logging setup
│       ├── model/               ← Training, evaluation, deployment
│       ├── pipeline/            ← Main orchestrating pipeline
│       ├── preprocess/          ← Feature engineering, imputation, scaling
│       ├── reporting/           ← Drift checks (data/model), Deepchecks
│       ├── utils/               ← Generic helper functions
│       ├── templates/           ← HTML templates for API
│       └── app.py               ← Flask server
│
├── artifacts/                   ← Auto-generated model assets
│   ├── data/                    ← Raw and preprocessed data
│   ├── model/                   ← .pkl models, encoders, scalers
│   ├── reports/                 ← Drift and train performance reports
│   └── logs/                    ← Application logs
│
├── .env                         ← Secure credentials (e.g., DB URL)
├── requirements.txt             ← Python dependencies
├── pyproject.toml               ← Project metadata + setup
├── Dockerfile                   ← Containerization setup
└── README.md                    ← 📍 You're here
```

---

## ⚙️ Features

* Supabase integration (PostgreSQL)

* Full preprocessing: encoding, imputation, feature engineering

* Scalable model training with Random Forest and XGBoost

* Model evaluation + drift detection (Deepchecks)

* Flask REST API with beautiful UI

* Docker-ready deployment

* Logs, reports, and metrics tracked in `artifacts/`

---

## 📊 Tech Stack

* **Python 3.10+**
* **SQLAlchemy (Postgres via Supabase)**
* **Flask**
* **Deepchecks** (data/model drift)
* **Docker** for containerization

---

## Prerequisite: Please make sure your data is present in supabase database

---

## 🔄 Supabase Setup (Restore SQL File)

Follow these steps to upload your `.sql` backup into your Supabase PostgreSQL database.

---

### ✅ Step-by-Step Instructions

#### **Step 1: Install PostgreSQL Tools**

* Download and install PostgreSQL from:
  👉 [https://www.enterprisedb.com/downloads/postgres-postgresql-downloads](https://www.enterprisedb.com/downloads/postgres-postgresql-downloads)

  ![alt text](./images/db.png)

---

#### **Step 2: Add PostgreSQL `bin` to Environment PATH**

After installation, add this path to your **Environment Variables → System `Path`**:

```
C:\Program Files\PostgreSQL\15\bin
```

Replace `15` with your installed version.

---

#### **Step 3: Verify Setup**

Open **Command Prompt** and run:

```bash
psql --version
```

You should see the PostgreSQL version printed if setup is correct.

![alt text](./images/cmd.png)
---

#### **Step 4: Create a Supabase Project**

* Go to 👉 [https://app.supabase.com/](https://app.supabase.com/)
* Create a project and go to **Project Settings → Database**
* Copy the **connection string**

Example format:

```
postgresql://postgres:[YOUR_PASSWORD]@db.xxxxx.supabase.co:5432/postgres
```

---

#### **Step 5: Run the Restore Command**

Now run the following command in **Command Prompt** (CMD):

```bash
psql "postgresql://postgres:[YOUR_PASSWORD]@db.ygltpynxtskiiharvxgz.supabase.co:5432/postgres" 
  -f "{FILEPATH}/data/postgres_file/ml-monitoring-backup.sql"
```
✅ Replace `[YOUR_PASSWORD]` with your actual Supabase password.

Example

```bash
psql "postgresql://postgres:password@db.ygltpynxtskiiharvxgz.supabase.co:5432/postgres" 
  -f "D:\Jyoti\End-to-End-DS-Capstone-Project\data\postgres_file\ml-monitoring-backup.sql"
```
![alt text](./images/cmd-run.png)


#### Once this command runs succesfully in your supabase dashboard tables tab you'll be able to see the details and using table editor you'll be able to see all entries

Sample snapshots

![alt text](./images/supabasedb.png)



![alt text](./images/tables.png)
---

### 💡 Tips

* Make sure port `5432` is open and accessible from your network.

---



## 🚀 Getting Started

1. **Clone the repo**

```bash
git clone https://github.com/your-repo/loan-eligibility.git
cd loan-eligibility
```

2. **Set up `.env`**

```env
SUPABASE_DB_URL=your_postgres_url
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Run pipeline**

```bash
python src/loan_eligibility/pipeline/pipeline.py
```

5. **Start API**

```bash
python src/loan_eligibility/app.py
```

Then visit: `http://localhost:5100`

---

## 📂 Folder Descriptions

| Folder                        | Description                                    |
| ----------------------------- | ---------------------------------------------- |
| `data/`                       | Input CSV or SQL backup                        |
| `src/loan_eligibility/config` | Central paths, constants, `.env` handling      |
| `data/database.py`            | Fetch from Supabase and collect to artifacts   |
| `model/train.py`              | Trains models, selects best via evaluation     |
| `model/deploy.py`             | Saves selected model and creates deploy report |
| `reporting/`                  | Deepchecks + Drift checks                      |
| `pipeline.py`                 | Runs end-to-end pipeline                       |
| `app.py`                      | Flask API interface                            |
| `notebook/`                   | Exploratory notebook for experimentation       |

---

## 📦 Docker Support

Build image:

```bash
docker build -t loan-eligibility .
```

Run container:

```bash
docker run --env-file .env -p 5100:5100 loan-eligibility
```

Optional: Push to Docker Hub:

```bash
docker tag loan-eligibility yourusername/loan-eligibility
docker push yourusername/loan-eligibility
```

---

## 📈 Model Performance

After training, a model is selected and saved with:

* `*_train_report.json`
* `*_rf.pkl`, `*_gb.pkl`

Evaluation includes:

* AUC, F1, Precision, Recall
* Drift AUC scores
* Data quality metrics

---

## 📬 API Usage

**Endpoint:** `POST /predict`

**JSON payload:**

```json
{
  "loan_id": "abc123",
  "customer_id": "xyz456",
  "application_time": "2015-04-25 12:50:00",
  "current_loan_amount": 10000,
  "term": "short term",
  "purpose": "debt consolidation",
  ...
}
```

**Response:**

```json
{
  "prediction": "loan given"
}
```

---

## 🧪 Testing Notebook

Inside `notebook/notebook.ipynb`:

* Manual EDA
* Modular feature engineering
* Model training with RF and Gradient Boosting

---

