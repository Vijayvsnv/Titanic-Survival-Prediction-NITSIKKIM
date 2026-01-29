# Titanic Survival Prediction – MLOps Technical Assessment

## Overview
This project is an enhanced version of an existing Titanic survival prediction system.
The goal was to improve the model performance and extend the workflow by applying
MLOps best practices such as reproducible pipelines, model evaluation, artifact logging,
and conditional model promotion.

The baseline Logistic Regression model was replaced with a Random Forest classifier
to better capture non-linear patterns in the dataset.

---

## What Was Implemented and Why
- **Model Improvement**: Logistic Regression was replaced with Random Forest to improve accuracy.
- **Preprocessing Pipeline**: Missing values handled using `SimpleImputer` and feature scaling using `StandardScaler`.
- **Evaluation Step**: Model accuracy is evaluated on a test set.
- **Artifact Logging**: Trained model is saved using `joblib`.
- **Model Registry**: A JSON-based registry is used to track the production model version and metric.
- **Conditional Deployment Logic**: A new model is approved only if its accuracy is greater than or equal to the current production model.

This design demonstrates reproducibility, governance, and controlled model promotion, which are core MLOps principles.

---

## How to Run the Project

### 1. Install dependencies
```bash
pip install -r requirements.txt



###run projec 
python mlops/pipeline.py




###Project Structure (Logical View)

train.py – Model training and preprocessing pipeline

evaluate.py – Model evaluation logic

pipeline.py – End-to-end orchestration with conditional deployment logic

artifacts/model.joblib – Saved trained model

model_registry/production.json – Production model metadata

train.csv – Dataset



Assumptions and Limitations

Accuracy is used as the primary evaluation metric.

Model registry is file-based (JSON) and local.

No live monitoring or cloud deployment is implemented.
