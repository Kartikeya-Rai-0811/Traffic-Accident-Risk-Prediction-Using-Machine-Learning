from src.components.data_transformation import (
    DataTransformation,
    identify_columns
)
import os
import sys
import pickle
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.logger import logging
from src.exception import CustomException


class ModelTrainer:
    def __init__(self):
        self.model_path = os.path.join("artifacts", "model.pkl")

        self.candidates = {
            "LogisticRegression": LogisticRegression(max_iter=1000),

            "RandomForest": RandomForestClassifier(
                random_state=42
            ),

            "XGBoost": XGBClassifier(
                eval_metric="mlogloss",
                random_state=42
            ),
        }

    def evaluate_models(self, train_path):
        try:
            train_df = pd.read_csv(train_path)

            numeric_cols, categorical_cols = identify_columns(train_df)

            X_train = train_df.drop(
                columns=["Accident_Risk", "Timestamp"]
            )

            encoder = LabelEncoder()
            y_train = encoder.fit_transform(train_df["Accident_Risk"])

            scores = {}

            for name, model in self.candidates.items():

                preprocessor = DataTransformation().get_data_transformer(
                    numeric_cols, categorical_cols
                )

                pipeline = Pipeline([
                    ("preprocessor", preprocessor),
                    ("model", model)
                ])

                cv_scores = cross_val_score(
                    pipeline,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="roc_auc_ovr",
                    error_score="raise"
                )

                scores[name] = cv_scores.mean()

                logging.info(
                    f"{name}: Mean CV AUC = {scores[name]:.4f}"
                )

                print(f"{name}: {scores[name]:.4f}")

            return scores

        except Exception as e:
            raise CustomException(e, sys)

    def tune_best_model(self, train_path, scores):
        try:
            train_df = pd.read_csv(train_path)

            numeric_cols, categorical_cols = identify_columns(train_df)

            X_train = train_df.drop(
                columns=["Accident_Risk", "Timestamp"]
            )

            encoder = LabelEncoder()
            y_train = encoder.fit_transform(train_df["Accident_Risk"])

            param_grids = {
                "LogisticRegression": {
                    "model__C": [0.01, 0.1, 1, 10]
                },
                "RandomForest": {
                    "model__n_estimators": [100, 200],
                    "model__max_depth": [5, 10, None]
                },
                "XGBoost": {
                    "model__max_depth": [3, 5, 7],
                    "model__learning_rate": [0.01, 0.1, 0.3]
                }
            }

            best_name = max(scores, key=scores.get)

            preprocessor = DataTransformation().get_data_transformer(
                numeric_cols, categorical_cols
            )

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", self.candidates[best_name])
            ])

            search = GridSearchCV(
                pipeline,
                param_grids[best_name],
                cv=5,
                scoring="roc_auc_ovr",
                n_jobs=-1,
                error_score="raise"
            )

            search.fit(X_train, y_train)

            print("\nSelected Model:", best_name)
            print("Best Parameters:", search.best_params_)
            print("Best CV AUC:", round(search.best_score_, 4))

            logging.info(f"Selected model: {best_name}")
            logging.info(f"Best parameters: {search.best_params_}")
            logging.info(f"Best CV AUC: {search.best_score_:.4f}")

            return search.best_estimator_, encoder, best_name, search.best_score_

        except Exception as e:
            raise CustomException(e, sys)
            def evaluate_best_model(self, test_path, best_model, encoder):
                try:
                    test_df = pd.read_csv(test_path)

                    X_test = test_df.drop(
                        columns=["Accident_Risk", "Timestamp"]
                    )

                    y_test = encoder.transform(test_df["Accident_Risk"])

                    predictions = best_model.predict(X_test)
                    probabilities = best_model.predict_proba(X_test)

                    test_auc = roc_auc_score(
                        y_test,
                        probabilities,
                        multi_class="ovr",
                        average="macro"
                    )

                    print("\nFinal Test AUC:", round(test_auc, 4))

                    print("\nClassification Report:")
                    print(classification_report(
                        y_test,
                        predictions,
                        target_names=encoder.classes_
                    ))

                    logging.info(f"Final Test AUC: {test_auc:.4f}")

                    return test_auc

                except Exception as e:
                    raise CustomException(e, sys)
                    def save_model(self, best_model, encoder):
                        try:
                            os.makedirs("artifacts", exist_ok=True)

                            with open(self.model_path, "wb") as f:
                                pickle.dump(best_model, f)

                            with open("artifacts/label_encoder.pkl", "wb") as f:
                                pickle.dump(encoder, f)

                            print("\nBest model saved successfully")
                            print("Label encoder saved successfully")

                            logging.info("Best model and label encoder saved")

                        except Exception as e:
                            raise CustomException(e, sys)


    def evaluate_best_model(self, test_path, best_model, encoder):
        try:
            test_df = pd.read_csv(test_path)

            X_test = test_df.drop(
                columns=["Accident_Risk", "Timestamp"]
            )

            y_test = encoder.transform(test_df["Accident_Risk"])

            predictions = best_model.predict(X_test)
            probabilities = best_model.predict_proba(X_test)

            test_auc = roc_auc_score(
                y_test,
                probabilities,
                multi_class="ovr",
                average="macro"
            )

            print("\nFinal Test AUC:", round(test_auc, 4))

            print("\nClassification Report:")
            print(classification_report(
                y_test,
                predictions,
                target_names=encoder.classes_
            ))

            logging.info(f"Final Test AUC: {test_auc:.4f}")

            return test_auc

        except Exception as e:
            raise CustomException(e, sys)

    def save_model(self, best_model, encoder):
        try:
            os.makedirs("artifacts", exist_ok=True)

            with open(self.model_path, "wb") as f:
                pickle.dump(best_model, f)

            with open("artifacts/label_encoder.pkl", "wb") as f:
                pickle.dump(encoder, f)

            print("\nBest model saved successfully")
            print("Label encoder saved successfully")

            logging.info("Best model and label encoder saved")

        except Exception as e:
            raise CustomException(e, sys)
