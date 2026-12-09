# Predictive Analysis Project

## Project Overview

This project focuses on building a machine learning system for predictive analysis. The goal is to develop a reproducible end-to-end machine learning project with a clean project structure, data processing, model training, and prediction pipelines.

## Dataset

The project will use the dataset provided for the predictive analysis problem. The raw dataset will be stored inside:

`data/raw/`

Further details about the dataset, features, preprocessing, and modelling will be added as the project progresses through the upcoming units.

## Project Structure

```text
CSD 403/
├── data/
│   └── raw/
├── notebooks/
│   └── 01_eda.py
├── src/
│   ├── __init__.py
│   ├── logger.py
│   ├── exception.py
│   ├── data_prep.py
│   ├── model.py
│   ├── components/
│   │   ├── __init__.py
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   └── pipeline/
│       ├── train_pipeline.py
│       └── predict_pipeline.py
├── artifacts/
├── requirements.txt
├── README.md
└── .gitignore

## Unit 5 - Model Training and Hyperparameter Tuning

### Model Comparison

| Model | 5-Fold CV ROC-AUC |
|---|---:|
| Logistic Regression | 0.8270 |
| Random Forest | 0.7988 |
| XGBoost | 0.7980 |

### Final Model Performance

- Selected Model: Logistic Regression
- Hyperparameter Tuning: GridSearchCV
- Best Hyperparameter: C = 0.1
- Tuned CV ROC-AUC: 0.8271
- Final Test ROC-AUC: 0.8307
- Accuracy: 67%
- Macro F1-Score: 0.63
- CV-Test AUC Gap: -0.0036

### Model Selection Justification

Logistic Regression was selected because it achieved
the highest cross-validation ROC-AUC among all three
candidate models.

### Overfitting Analysis

The cross-validation and test ROC-AUC scores are close,
indicating no significant evidence of overfitting.
Medium-risk classification remains comparatively weaker.

### Generated Artifacts

- artifacts/model.pkl
- artifacts/label_encoder.pkl
## Live Deployment

The Traffic Accident Risk Prediction application is deployed on Render.

Live Website: https://traffic-accident-risk-prediction-using.onrender.com

### Project Results
- Dataset: 10,000 records after cleaning
- Selected Model: Logistic Regression
- Best Cross-Validation AUC: 0.8271
- Final Test AUC: 0.8307
- Test Accuracy: 67%
- Deployment: Flask + Gunicorn + Render

The application predicts Low, Medium, or High accident risk based on traffic, road, and weather conditions.
