<div align="center">

# 🎯 Customer Categorizer

### **AI-Powered Customer Segmentation using Unsupervised Clustering & Supervised Classification**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=for-the-badge&logo=mongodb&logoColor=white)](https://www.mongodb.com/)
[![AWS S3](https://img.shields.io/badge/AWS_S3-232F3E?style=for-the-badge&logo=amazonaws&logoColor=white)](https://aws.amazon.com/s3/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Azure](https://img.shields.io/badge/Azure-0078D4?style=for-the-badge&logo=microsoftazure&logoColor=white)](https://azure.microsoft.com/)
[![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=github-actions&logoColor=white)](https://github.com/features/actions)

---

*An end-to-end machine learning system that segments customers into distinct behavioral clusters based on demographics, purchasing habits, and engagement patterns — then classifies new customers in real-time through a production-grade web application.*

[Getting Started](#-getting-started) · [Architecture](#-system-architecture) · [Pipeline](#-ml-pipeline-deep-dive) · [API Reference](#-api-reference) · [Deployment](#-deployment)

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [ML Pipeline Deep Dive](#-ml-pipeline-deep-dive)
  - [Stage 1 — Data Ingestion](#stage-1--data-ingestion)
  - [Stage 2 — Data Validation](#stage-2--data-validation)
  - [Stage 3 — Data Transformation](#stage-3--data-transformation)
  - [Stage 4 — Model Training](#stage-4--model-training)
  - [Stage 5 — Model Evaluation](#stage-5--model-evaluation)
  - [Stage 6 — Model Pusher](#stage-6--model-pusher)
  - [Prediction Pipeline](#prediction-pipeline)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Environment Variables](#environment-variables)
  - [Database Setup](#database-setup)
  - [Running the Application](#running-the-application)
- [API Reference](#-api-reference)
- [Configuration Reference](#-configuration-reference)
- [Input Features Dictionary](#-input-features-dictionary)
- [Deployment](#-deployment)
  - [Docker](#docker)
  - [Azure Web App with CI/CD](#azure-web-app-with-cicd)
- [Notebooks & EDA](#-notebooks--eda)
- [Tech Stack](#-tech-stack)
- [License](#-license)

---

## 🔍 Overview

**Customer Categorizer** is a production-ready machine learning system designed to solve one of the most impactful problems in marketing analytics: **customer segmentation**. It goes beyond simple rule-based grouping by leveraging a **two-stage ML approach**:

1. **Unsupervised Clustering** — Discovers natural customer groupings using PCA dimensionality reduction followed by KMeans clustering.
2. **Supervised Classification** — Trains a classifier (Logistic Regression with GridSearchCV hyperparameter tuning) on the discovered clusters, enabling real-time prediction of which segment a new customer belongs to.

The system ingests raw marketing campaign data from MongoDB, engineers 21 behavioral features, validates data integrity with drift detection, and produces a trained model that is version-controlled in AWS S3 — all orchestrated through a modular, artifact-driven pipeline.

### 🧠 What Problem Does This Solve?

| Without Segmentation | With Customer Categorizer |
|---|---|
| One-size-fits-all marketing | Targeted campaigns per cluster |
| Wasted ad spend on wrong audiences | Optimized budget allocation |
| No understanding of customer diversity | Clear behavioral profiles |
| Reactive decision-making | Data-driven strategic planning |

### 🎯 Customer Clusters Explained

The model segments customers into **3 distinct clusters** based on their behavioral patterns:

| Cluster | Profile | Characteristics |
|:---:|---|---|
| **0** | 💰 High-Value Customers | High income, high spending, preference for premium products (wines, meat), catalog & store shoppers |
| **1** | 🛒 Mid-Tier Engaged | Moderate income and spending, balanced shopping across channels, responsive to promotions |
| **2** | 🏷️ Budget-Conscious | Lower income, deal-seeking behavior, high web visits, discount-driven purchases |

---

## ✨ Key Features

- **🔄 End-to-End ML Pipeline** — Fully automated training pipeline from data ingestion to model deployment, with artifact tracking at every stage.
- **📊 Intelligent Feature Engineering** — 21 derived features from raw campaign data, including customer age calculation, family size derivation, total spending aggregation, and encoding of categorical variables.
- **🔍 Data Drift Detection** — Automated statistical drift detection using [Evidently AI](https://www.evidentlyai.com/) to ensure model reliability over time.
- **🧹 Robust Preprocessing** — Dual-pipeline preprocessing with `StandardScaler` for regular features and `PowerTransformer` for outlier-prone features, plus `SimpleImputer` for missing value handling.
- **📉 Dimensionality Reduction** — PCA (2 components) for effective cluster visualization and computation efficiency before KMeans clustering.
- **🤖 Automated Model Selection** — GridSearchCV-based hyperparameter tuning via `neuro_mf` ModelFactory to find the optimal classifier configuration.
- **📈 Model Versioning & Evaluation** — Automatic comparison of newly trained models against the production model in S3; only superior models get promoted.
- **🐳 Docker-Ready** — Containerized with a lightweight Python 3.8 slim image for consistent deployment.
- **🚀 CI/CD with GitHub Actions** — Automated build, push to Azure Container Registry, and deploy to Azure Web App on every `main` branch push.
- **🌐 Real-Time Web Interface** — Clean Bootstrap-based web form for instant customer cluster predictions via FastAPI.
- **☁️ Cloud-Native** — MongoDB Atlas for data storage, AWS S3 for model registry, Azure for application hosting.

---

## 🏗 System Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          CUSTOMER CATEGORIZER SYSTEM                        │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌─────────────┐    ┌──────────────────────────────────────────────────┐     │
│  │  MongoDB     │───▶│              TRAINING PIPELINE                  │     │
│  │  Atlas       │    │                                                  │     │
│  │  (Raw Data)  │    │  ┌───────┐  ┌────────┐  ┌──────────┐  ┌──────┐ │     │
│  └─────────────┘    │  │Ingest │─▶│Validate│─▶│Transform │─▶│Train │ │     │
│                      │  └───────┘  └────────┘  └──────────┘  └──┬───┘ │     │
│                      │       │          │           │            │      │     │
│                      │       ▼          ▼           ▼            ▼      │     │
│                      │   [artifacts] [drift    [preprocessor] [model]  │     │
│                      │              report]     [clusters]             │     │
│                      └───────────────────────────────────┬────────────┘     │
│                                                           │                  │
│                                    ┌──────────────────────▼───────────┐     │
│                                    │       MODEL EVALUATION           │     │
│                                    │  Compare with S3 production model│     │
│                                    │  Accept only if F1 improves      │     │
│                                    └──────────────┬──────────────────┘     │
│                                                    │                        │
│                                    ┌───────────────▼──────────────────┐     │
│                                    │         MODEL PUSHER             │     │
│  ┌─────────────┐                  │  Upload best model to AWS S3     │     │
│  │  AWS S3      │◀────────────────│  (customer-segmentation-bucket)  │     │
│  │  (Model      │                  └─────────────────────────────────┘     │
│  │   Registry)  │                                                          │
│  └──────┬──────┘                                                          │
│          │                                                                  │
│          │         ┌──────────────────────────────────────────────────┐     │
│          └────────▶│            PREDICTION PIPELINE                   │     │
│                    │                                                  │     │
│                    │  User Input ──▶ Schema Validation ──▶ S3 Model  │     │
│                    │               ──▶ Preprocess ──▶ Predict Cluster │     │
│                    └───────────────────────┬──────────────────────────┘     │
│                                            │                                │
│  ┌─────────────────────────────────────────▼──────────────────────────────┐ │
│  │                        FASTAPI WEB APPLICATION                         │ │
│  │              http://0.0.0.0:5000  •  Bootstrap UI  •  Jinja2           │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                    CI/CD — GITHUB ACTIONS → AZURE                      │ │
│  │   Push to main ──▶ Docker Build ──▶ ACR Push ──▶ Azure Web App Deploy │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔬 ML Pipeline Deep Dive

The training pipeline is a **6-stage artifact-driven workflow** where each stage produces immutable artifacts consumed by downstream stages. Every stage is independently testable, logged, and exception-handled.

### Stage 1 — Data Ingestion

> **Component:** `src/components/data_ingestion.py`  
> **Config:** `DataIngestionConfig`  
> **Artifact:** `DataIngestionArtifact`

```
MongoDB Collection ──▶ Feature Store CSV ──▶ Train/Test Split (80/20)
```

**What happens:**
1. Connects to MongoDB Atlas via `MongoDBClient` and exports the `customer_segmentation` collection as a Pandas DataFrame.
2. Drops irrelevant columns defined in `config/schema.yaml` (`ID`, `Z_CostContact`, `Z_Revenue`).
3. Saves the raw data to a feature store directory as `customer.csv`.
4. Performs an 80/20 train-test split using `sklearn.model_selection.train_test_split`.
5. Persists `train.csv` and `test.csv` under the timestamped artifact directory.

**Artifact Output:**
```
artifact/<timestamp>/data_ingestion/
├── feature_store/
│   └── customer.csv          # Raw exported data
└── ingested/
    ├── train.csv              # 80% training data
    └── test.csv               # 20% test data
```

---

### Stage 2 — Data Validation

> **Component:** `src/components/data_validation.py`  
> **Config:** `DataValidationConfig`  
> **Artifact:** `DataValidationArtifact`

```
Train/Test CSVs ──▶ Schema Validation ──▶ Drift Detection ──▶ Validation Report
```

**What happens:**
1. **Schema Validation** — Verifies that both train and test datasets have the exact number of columns defined in `config/schema.yaml` (25 columns with specific dtypes).
2. **Data Drift Detection** — Uses Evidently AI's `DataDriftProfileSection` to statistically compare the train set (reference) against the test set (current). Generates a comprehensive drift report.
3. **Validation Decision** — The pipeline proceeds only if:
   - ✅ Train schema columns match the expected schema
   - ✅ Test schema columns match the expected schema
   - ✅ No significant dataset-level drift is detected

**Artifact Output:**
```
artifact/<timestamp>/data_validation/
├── validated/                 # Valid data files (if passed)
├── invalid/                   # Invalid data files (if failed)
└── drift_report/
    └── report.yaml            # Detailed drift analysis report
```

---

### Stage 3 — Data Transformation

> **Component:** `src/components/data_transformation.py` + `src/components/data_clustering.py`  
> **Config:** `DataTransformationConfig`, `PCAConfig`, `SimpleImputerConfig`  
> **Artifact:** `DataTransformationArtifact`

This is the **most complex stage**, performing three distinct operations:

#### 3a. Feature Engineering (`get_new_features`)

Transforms raw marketing campaign data into 21 meaningful behavioral features:

| # | Feature | Derivation Logic |
|---|---|---|
| 1 | `Age` | `2022 - Year_Birth` |
| 2 | `Education` | Ordinal encoding: Basic→0, 2n Cycle→1, Graduation→2, Master→3, PhD→4 |
| 3 | `Marital Status` | Binary: Married/Together→1, Others→0 |
| 4 | `Parental Status` | Binary: Has children→1, No children→0 |
| 5 | `Children` | `Kidhome + Teenhome` |
| 6 | `Income` | Original (float) |
| 7 | `Total_Spending` | Sum of all product spending (Wines + Fruits + Meat + Fish + Sweets + Gold) |
| 8 | `Days_as_Customer` | `today() - Dt_Customer` (in days) |
| 9 | `Recency` | Days since last purchase |
| 10 | `Wines` | Amount spent on wines (last 2 years) |
| 11 | `Fruits` | Amount spent on fruits (last 2 years) |
| 12 | `Meat` | Amount spent on meat products (last 2 years) |
| 13 | `Fish` | Amount spent on fish products (last 2 years) |
| 14 | `Sweets` | Amount spent on sweet products (last 2 years) |
| 15 | `Gold` | Amount spent on gold products (last 2 years) |
| 16 | `Web` | Number of web purchases |
| 17 | `Catalog` | Number of catalog purchases |
| 18 | `Store` | Number of store purchases |
| 19 | `Discount Purchases` | Number of purchases with discount |
| 20 | `Total Promo` | Sum of all accepted campaign offers (Cmp1-5) |
| 21 | `NumWebVisitsMonth` | Monthly website visits |

#### 3b. Preprocessing (`transform_data`)

A dual-pipeline `ColumnTransformer` handles two groups of features differently:

```
┌────────────────────────────────────────────────────────┐
│                   ColumnTransformer                     │
│                                                         │
│  ┌──────────────────────┐  ┌─────────────────────────┐ │
│  │  Numeric Pipeline    │  │  Outlier Pipeline        │ │
│  │  ─────────────────   │  │  ───────────────────     │ │
│  │  SimpleImputer(0)    │  │  SimpleImputer(0)        │ │
│  │  StandardScaler()    │  │  PowerTransformer()      │ │
│  │                      │  │  (Yeo-Johnson, std=True) │ │
│  │  Features:           │  │                           │ │
│  │  Education, Marital, │  │  Features:                │ │
│  │  Parental, Children, │  │  Wines, Fruits, Meat,     │ │
│  │  Income, Days, etc.  │  │  Fish, Sweets, Gold,      │ │
│  │                      │  │  Age, Total_Spending      │ │
│  └──────────────────────┘  └─────────────────────────┘ │
└────────────────────────────────────────────────────────┘
```

> **Why PowerTransformer for outliers?** — Features like `Wines`, `Meat`, and `Total_Spending` exhibit heavy right-skew. The Yeo-Johnson power transformation normalizes their distribution while handling zero values, making them suitable for distance-based clustering.

#### 3c. Clustering (`initialize_clustering`)

```
Preprocessed Data ──▶ PCA (2 components) ──▶ KMeans (k=3) ──▶ Cluster Labels
```

1. **PCA** reduces the 21 features to 2 principal components (configured via `PCAConfig`).
2. **KMeans** (k=3) discovers 3 natural clusters in the reduced space.
3. Cluster labels are appended as the `cluster` column (target variable).

**Artifact Output:**
```
artifact/<timestamp>/data_transformation/
├── transformed/
│   ├── train.npy              # Numpy array: features + cluster labels
│   └── test.npy               # Numpy array: features + cluster labels
└── transformed_object/
    └── preprocessing.pkl      # Fitted ColumnTransformer (serialized)
```

---

### Stage 4 — Model Training

> **Component:** `src/components/model_trainer.py`  
> **Config:** `ModelTrainerConfig`  
> **Artifact:** `ModelTrainerArtifact`

```
Clustered Train Data ──▶ ModelFactory (GridSearchCV) ──▶ Best Model Selection ──▶ CustomerSegmentationModel
```

**What happens:**
1. Loads the transformed numpy arrays and separates features (X) from cluster labels (y).
2. Uses `neuro_mf.ModelFactory` to read model candidates from `config/model.yaml`.
3. Performs **GridSearchCV** (3-fold CV) to tune hyperparameters:
   - **Logistic Regression**: C=1000, max_iter=500, penalty=l2, solver=lbfgs
4. Validates that the best model exceeds the **minimum accuracy threshold** of 0.6.
5. Wraps the fitted preprocessor + best classifier into a `CustomerSegmentationModel` object that combines both in a single predict call.
6. Serializes the composite model to `model.pkl`.

**Artifact Output:**
```
artifact/<timestamp>/model_trainer/
└── trained_model/
    └── model.pkl              # CustomerSegmentationModel (preprocessor + classifier)
```

---

### Stage 5 — Model Evaluation

> **Component:** `src/components/model_evaluation.py`  
> **Config:** `ModelEvaluationConfig`  
> **Artifact:** `ModelEvaluationArtifact`

```
Newly Trained Model vs. Production Model (S3) ──▶ F1 Score Comparison ──▶ Accept/Reject
```

**What happens:**
1. Loads the newly trained model from the local artifact directory.
2. Attempts to fetch the current production model from AWS S3 (`customer-segmentation-bucket`).
3. Evaluates both models on the test set using **weighted F1 score**.
4. The new model is **accepted** only if its F1 score exceeds the production model's score.
5. Also computes precision and recall metrics via `ClassificationMetricArtifact`.

**Decision Logic:**
```python
is_model_accepted = trained_model_f1_score > best_model_f1_score
changed_accuracy  = trained_model_f1_score - best_model_f1_score
```

> If no production model exists in S3 (first training run), the new model is automatically accepted.

---

### Stage 6 — Model Pusher

> **Component:** `src/components/model_pusher.py`  
> **Config:** `ModelPusherConfig`  
> **Artifact:** `ModelPusherArtifact`

```
Accepted Model ──▶ Upload to AWS S3 ──▶ Production Ready
```

**What happens:**
1. Only executes if `ModelEvaluationArtifact.is_model_accepted == True`.
2. Uploads the serialized `model.pkl` to the S3 bucket (`customer-segmentation-bucket`).
3. The uploaded model becomes the new production model for the prediction pipeline.

---

### Prediction Pipeline

> **Component:** `src/pipeline/prediction_pipeline.py`  
> **Real-time inference via the FastAPI web application**

```
User Form Input ──▶ DataFrame Creation ──▶ Load S3 Model ──▶ Predict ──▶ Cluster Label
```

**How it works:**
1. User submits 21 feature values through the Bootstrap web form.
2. `CustomerData.form_input_dataframe()` creates a typed DataFrame using the `config/prediction_schema.yaml` column schema.
3. `PredictionPipeline.get_trained_model()` lazily loads the production model from S3 via `CustomerClusterEstimator`.
4. The model's `predict()` method applies the saved preprocessor transformation, then classifies the customer.
5. The predicted cluster integer (0, 1, or 2) is rendered back on the web page.

---

## 📁 Project Structure

```
Customer-Categorizer-main/
│
├── 📄 app.py                          # FastAPI application entry point
├── 📄 setup.py                        # Package setup configuration
├── 📄 requirements.txt                # Python dependencies
├── 🐳 Dockerfile                      # Docker containerization config
├── 📄 .gitignore                      # Git ignore rules
├── 📄 .dockerignore                   # Docker build ignore rules
│
├── 📂 config/                         # YAML configuration files
│   ├── schema.yaml                    # Raw data schema & columns to drop
│   ├── model.yaml                     # Model selection & hyperparameter grid
│   └── prediction_schema.yaml         # Input feature schema for prediction
│
├── 📂 src/                            # Core ML source package
│   │
│   ├── 📂 components/                 # Pipeline stage implementations
│   │   ├── data_ingestion.py          # MongoDB → Feature Store → Train/Test
│   │   ├── data_validation.py         # Schema checks & drift detection
│   │   ├── data_transformation.py     # Feature engineering & preprocessing
│   │   ├── data_clustering.py         # PCA + KMeans clustering
│   │   ├── model_trainer.py           # GridSearchCV model training
│   │   ├── model_evaluation.py        # F1 comparison with production model
│   │   └── model_pusher.py            # Upload best model to S3
│   │
│   ├── 📂 pipeline/                   # Pipeline orchestrators
│   │   ├── train_pipeline.py          # End-to-end training orchestration
│   │   └── prediction_pipeline.py     # Real-time prediction workflow
│   │
│   ├── 📂 entity/                     # Data classes (configs & artifacts)
│   │   ├── config_entity.py           # Pipeline stage configurations
│   │   └── artifact_entity.py         # Pipeline stage output contracts
│   │
│   ├── 📂 constant/                   # Application constants
│   │   ├── application.py             # Host & port settings
│   │   ├── database.py                # MongoDB database & collection names
│   │   ├── env_variable.py            # Environment variable keys
│   │   ├── s3_bucket.py               # S3 bucket names
│   │   ├── 📂 training_pipeline/      # Training pipeline constants
│   │   └── 📂 prediction_pipeline/    # Prediction pipeline constants
│   │
│   ├── 📂 configuration/             # External service connections
│   │   ├── mongo_db_connection.py     # MongoDB Atlas client singleton
│   │   ├── aws_connection.py          # AWS S3 client configuration
│   │   └── insert_csv.py             # CSV → MongoDB insertion utility
│   │
│   ├── 📂 cloud_storage/             # Cloud storage abstraction
│   │   └── aws_storage.py            # S3 CRUD operations (upload, download, read)
│   │
│   ├── 📂 data_access/               # Data layer
│   │   └── customer_data.py          # MongoDB collection → DataFrame export
│   │
│   ├── 📂 ml/                         # ML model abstractions
│   │   ├── 📂 model/
│   │   │   ├── estimator.py           # CustomerSegmentationModel wrapper
│   │   │   └── s3_estimator.py        # S3-backed model load/save/predict
│   │   └── 📂 metric/
│   │       └── __init__.py            # F1, Precision, Recall calculations
│   │
│   ├── 📂 utils/                      # Shared utilities
│   │   └── main_utils.py             # YAML I/O, pickle I/O, model tuning
│   │
│   ├── 📂 exception/                  # Custom exception handling
│   │   └── __init__.py                # CustomerException with traceback
│   │
│   └── 📂 logger/                     # Centralized logging
│       └── __init__.py                # File-based logging configuration
│
├── 📂 templates/                      # Jinja2 HTML templates
│   └── customer.html                  # Web form for prediction input
│
├── 📂 static/css/                     # Static assets
│   └── style.css                      # Custom stylesheet
│
├── 📂 notebooks/                      # Jupyter notebooks (research & EDA)
│   ├── EDA.ipynb                      # Exploratory Data Analysis
│   ├── Feature_engineering_and_clustering.ipynb  # Feature engineering + clustering
│   ├── Feature_Selection_and_classification.ipynb # Model selection & classification
│   └── marketing_campaign.csv         # Sample dataset
│
├── 📂 flowchart/                      # Architecture diagrams (PNG)
│   ├── training pipeline.png
│   ├── prediction pipeline.png
│   ├── Data Ingestion.png
│   ├── data validation.png
│   ├── data transformation.png
│   ├── model trainer.png
│   ├── Model Evaluation.png
│   └── Model Pusher.png
│
├── 📂 docs/                           # Extended documentation
│   ├── manual_setup.md                # Azure manual infrastructure setup
│   └── automated_setup.md             # Automated infrastructure provisioning
│
├── 📂 scripts/                        # Shell scripts
│   ├── create_initial_setup.sh        # Azure resource group & storage setup
│   └── delete_initial_setup.sh        # Azure resource cleanup
│
├── 📂 assignment/                     # Project extension assignments
│   └── assignment.md                  # Suggested improvements & exercises
│
└── 📂 .github/workflows/             # CI/CD pipeline
    └── main.yml                       # GitHub Actions → Azure deployment
```

---

## 🚀 Getting Started

### Prerequisites

| Requirement | Version | Purpose |
|---|---|---|
| **Python** | 3.8+ | Runtime |
| **pip** | Latest | Package manager |
| **MongoDB Atlas** | — | Cloud database for raw customer data |
| **AWS Account** | — | S3 bucket for model registry |
| **Docker** *(optional)* | 20+ | Containerized deployment |
| **Azure Account** *(optional)* | — | Cloud hosting via Web App Service |

### Installation

**1. Clone the repository:**

```bash
git clone https://github.com/<your-username>/Customer-Categorizer.git
cd Customer-Categorizer
```

**2. Create and activate a virtual environment:**

```bash
# Windows
python -m venv env
env\Scripts\activate

# Linux / macOS
python3 -m venv env
source env/bin/activate
```

**3. Install dependencies:**

```bash
pip install -r requirements.txt
```

**4. Install the source package:**

```bash
pip install -e .
```

### Environment Variables

Create a `.env` file in the project root or set these environment variables in your system:

```env
# MongoDB Connection
MONGO_DB_URL=mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority

# AWS Credentials (for S3 model registry)
AWS_ACCESS_KEY_ID=<your-aws-access-key>
AWS_SECRET_ACCESS_KEY=<your-aws-secret-key>
```

| Variable | Description |
|---|---|
| `MONGO_DB_URL` | MongoDB Atlas connection string. The database name is `ineuron` and the collection is `customer_segmentation`. |
| `AWS_ACCESS_KEY_ID` | AWS IAM access key with S3 read/write permissions. |
| `AWS_SECRET_ACCESS_KEY` | AWS IAM secret key corresponding to the access key. |

> ⚠️ **Important:** Never commit credentials to version control. Use environment variables or a secrets manager.

### Database Setup

The system expects a MongoDB collection named `customer_segmentation` in the `ineuron` database. To populate it:

1. Use the sample dataset at `notebooks/marketing_campaign.csv`.
2. Use the insertion utility at `src/configuration/insert_csv.py` or manually import:

```bash
mongoimport --uri "<MONGO_DB_URL>" \
            --db ineuron \
            --collection customer_segmentation \
            --type csv \
            --headerline \
            --file notebooks/marketing_campaign.csv
```

### Running the Application

**Start the FastAPI server:**

```bash
python app.py
```

The application starts on **http://0.0.0.0:5000** (configurable in `src/constant/application.py`).

---

## 📡 API Reference

| Method | Endpoint | Description |
|:---:|---|---|
| `GET` | `/` | Renders the customer segmentation web form |
| `POST` | `/` | Accepts form data, returns predicted cluster |
| `GET` | `/train` | Triggers the full training pipeline |

### `POST /` — Predict Customer Cluster

**Request:** HTML form data with the following fields:

```
Age, Education, Marital_Status, Parental_Status, Children,
Income, Total_Spending, Days_as_Customer, Recency,
Wines, Fruits, Meat, Fish, Sweets, Gold,
Web, Catalog, Store, Discount_Purchases, Total_Promo,
NumWebVisitsMonth
```

**Response:** Re-renders `customer.html` with the predicted cluster number.

```html
<!-- Response displays: -->
Customer is in Cluster : 0
```

### `GET /train` — Trigger Training Pipeline

**Response:**
- `200 OK` → `"Training successful !!"`
- `500 Error` → `"Error Occurred! <error_message>"`

> ⏱️ **Note:** Training runs synchronously and may take several minutes depending on data size. It executes all 6 pipeline stages sequentially.

---

## ⚙️ Configuration Reference

### `config/schema.yaml` — Data Schema

Defines the expected columns and their data types for the raw MongoDB data, plus columns to drop:

```yaml
columns:
  - Year_Birth: int64
  - Education: object
  - Marital_Status: object
  - Income: float64
  # ... (25 columns total)

drop_columns:
  - ID
  - Z_CostContact
  - Z_Revenue
```

### `config/model.yaml` — Model Configuration

Defines the model selection search space:

```yaml
grid_search:
  class: GridSearchCV
  module: sklearn.model_selection
  params:
    cv: 3
    verbose: 3

model_selection:
  module_0:
    class: LogisticRegression
    module: sklearn.linear_model
    params:
      C: 1000
      max_iter: 500
      multi_class: 'auto'
      penalty: 'l2'
      solver: 'lbfgs'
```

### `config/prediction_schema.yaml` — Prediction Input Schema

Defines the 21 input features and their expected types for the prediction pipeline:

```yaml
columns:
    Age:                int
    Education:          int
    Marital Status:     int
    Parental Status:    int
    Children:           int
    Income:           float
    Total_Spending:   float
    # ... (21 columns total)
```

### Key Pipeline Constants

| Constant | Value | Location |
|---|---|---|
| `TARGET_COLUMN` | `"cluster"` | `src/constant/training_pipeline/__init__.py` |
| `TRAIN_TEST_SPLIT_RATIO` | `0.2` | `src/constant/training_pipeline/__init__.py` |
| `MODEL_TRAINER_EXPECTED_SCORE` | `0.6` | `src/constant/training_pipeline/__init__.py` |
| `MODEL_EVALUATION_CHANGED_THRESHOLD` | `0.02` | `src/constant/training_pipeline/__init__.py` |
| `PCA_N_COMPONENTS` | `2` | `src/entity/config_entity.py` (PCAConfig) |
| `KMEANS_N_CLUSTERS` | `3` | `src/components/data_clustering.py` |
| `APP_HOST` | `0.0.0.0` | `src/constant/application.py` |
| `APP_PORT` | `5000` | `src/constant/application.py` |
| `DATABASE_NAME` | `"ineuron"` | `src/constant/database.py` |
| `COLLECTION_NAME` | `"customer_segmentation"` | `src/constant/database.py` |

---

## 📖 Input Features Dictionary

| # | Feature | Type | Description | Example |
|:---:|---|:---:|---|:---:|
| 1 | Age | `int` | Customer's age in years | `45` |
| 2 | Education | `int` | Education level (0=Basic, 1=2n Cycle, 2=Graduation, 3=Master, 4=PhD) | `2` |
| 3 | Marital Status | `int` | Living with partner (0=No, 1=Yes) | `1` |
| 4 | Parental Status | `int` | Has children (0=No, 1=Yes) | `1` |
| 5 | Children | `int` | Total number of children (kids + teens) | `2` |
| 6 | Income | `float` | Annual household income | `58138.0` |
| 7 | Total Spending | `float` | Total amount spent on all products (last 2 years) | `1617.0` |
| 8 | Days as Customer | `int` | Number of days since enrollment | `365` |
| 9 | Recency | `int` | Days since last purchase | `38` |
| 10 | Wines | `int` | Amount spent on wine (last 2 years) | `635` |
| 11 | Fruits | `int` | Amount spent on fruits (last 2 years) | `88` |
| 12 | Meat | `int` | Amount spent on meat products (last 2 years) | `546` |
| 13 | Fish | `float` | Amount spent on fish products (last 2 years) | `172.0` |
| 14 | Sweets | `int` | Amount spent on sweets (last 2 years) | `88` |
| 15 | Gold | `float` | Amount spent on gold products (last 2 years) | `88.0` |
| 16 | Web | `int` | Number of purchases via website | `8` |
| 17 | Catalog | `int` | Number of purchases via catalog | `10` |
| 18 | Store | `int` | Number of purchases in-store | `4` |
| 19 | Discount Purchases | `int` | Number of purchases with a discount | `7` |
| 20 | Total Promo | `int` | Number of promotional offers accepted | `3` |
| 21 | NumWebVisitsMonth | `int` | Website visits in the last month | `5` |

---

## 🐳 Deployment

### Docker

**Build the image:**

```bash
docker build -t customer-categorizer .
```

**Run the container:**

```bash
docker run -d \
  -p 5000:5000 \
  -e MONGO_DB_URL="<your-mongodb-url>" \
  -e AWS_ACCESS_KEY_ID="<your-key>" \
  -e AWS_SECRET_ACCESS_KEY="<your-secret>" \
  customer-categorizer
```

**Dockerfile breakdown:**

```dockerfile
FROM python:3.8.5-slim-buster    # Lightweight Python base image
WORKDIR /app                      # Set working directory
COPY . /app                       # Copy project files
RUN pip install -r requirements.txt  # Install dependencies
CMD ["python3", "app.py"]         # Start FastAPI server
```

### Azure Web App with CI/CD

The project includes a complete CI/CD pipeline using **GitHub Actions** that automatically deploys to **Azure Web App Service** on every push to `main`.

#### CI/CD Pipeline Flow

```
Push to main ──▶ GitHub Actions ──▶ Build Docker Image
    ──▶ Push to Azure Container Registry (ACR)
    ──▶ Deploy to Azure Web App Service
```

#### Required GitHub Secrets

| Secret | Description |
|---|---|
| `AZURE_LOGIN_SERVER` | ACR login server URL (e.g., `yourregistry.azurecr.io`) |
| `REGISTRY_USERNAME` | ACR admin username |
| `REGISTRY_PASSWORD` | ACR admin password |
| `REPO_NAME` | Container repository name |
| `AZURE_CREDENTIALS` | Azure service principal JSON credentials |

#### Azure Infrastructure Setup

Detailed setup instructions are available in the `docs/` directory:

- **[`docs/manual_setup.md`](docs/manual_setup.md)** — Step-by-step manual Azure setup (Container Registry, Web App, Service Principal)
- **[`docs/automated_setup.md`](docs/automated_setup.md)** — Automated infrastructure provisioning

Quick infrastructure creation via Azure CLI:

```bash
# Create resource group
az group create -n customer0123tfstate -l eastus2

# Create storage account
az storage account create -n customer0123tfstate \
  -g customer0123tfstate -l eastus2 --sku "Standard_LRS"

# Create storage container for Terraform state
az storage container create -n tfstate \
  --account-name customer0123tfstate
```

---

## 📓 Notebooks & EDA

The `notebooks/` directory contains the complete research workflow that preceded the production pipeline:

| Notebook | Description |
|---|---|
| **`EDA.ipynb`** | Comprehensive Exploratory Data Analysis — distributions, correlations, missing values, outlier detection across all customer attributes |
| **`Feature_engineering_and_clustering.ipynb`** | Feature creation, PCA dimensionality reduction, KMeans elbow method, silhouette analysis, and cluster profiling |
| **`Feature_Selection_and_classification.ipynb`** | Model comparison (Logistic Regression, Decision Trees, etc.), hyperparameter tuning, and classification performance evaluation |

> The insights from these notebooks directly inform the feature engineering logic in `data_transformation.py` and the model configuration in `model.yaml`.

---

## 🛠 Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Web Framework** | FastAPI + Uvicorn | Async API server with high performance |
| **Templating** | Jinja2 + Bootstrap 5 | Server-side rendered UI |
| **ML / Data Science** | scikit-learn, XGBoost, Pandas, NumPy | Model training, preprocessing, data manipulation |
| **Clustering** | KMeans + PCA (scikit-learn) | Unsupervised customer segmentation |
| **Class Imbalance** | imbalanced-learn (SMOTETomek) | Resampling capability |
| **Data Drift** | Evidently AI | Statistical drift detection |
| **Model Selection** | neuro_mf (ModelFactory) | Automated GridSearchCV-based model selection |
| **Database** | MongoDB Atlas (PyMongo) | Cloud-hosted document database |
| **Model Registry** | AWS S3 (boto3) | Versioned model storage |
| **Containerization** | Docker | Application packaging |
| **CI/CD** | GitHub Actions | Automated testing & deployment |
| **Cloud Hosting** | Azure Web App Service | Production hosting |
| **Serialization** | Pickle, NumPy | Model & data persistence |
| **Logging** | Python logging | Centralized file-based logging |
| **Configuration** | YAML | Externalized pipeline configuration |

---

## 🤝 Contributing

Contributions are welcome! Check out the **[assignment challenges](assignment/assignment.md)** for guided improvement ideas:

1. 🔄 Replace Logistic Regression with a higher-performing algorithm (e.g., XGBoost, Random Forest)
2. 📉 Replace PCA with LDA for dimensionality reduction
3. 🔁 Migrate CI/CD from GitHub Actions to CircleCI
4. 🗄️ Migrate database from MongoDB to Apache Cassandra
5. ☁️ Deploy on AWS instead of Azure

---

## 📄 License

This project is built for educational and demonstrational purposes.

---

<div align="center">

**Built with ❤️ using Python, scikit-learn, and FastAPI**

*If this project helped you, consider giving it a ⭐*

</div>
