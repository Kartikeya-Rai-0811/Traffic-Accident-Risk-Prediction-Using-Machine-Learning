import pickle
import sys
import pandas as pd

from src.exception import CustomException


class CustomData:
    def __init__(self, **kwargs):
        self.data = kwargs

    def to_dataframe(self):
        try:
            return pd.DataFrame([self.data])

        except Exception as e:
            raise CustomException(e, sys)


class PredictPipeline:
    def __init__(self):
        self.model_path = "artifacts/model.pkl"
        self.encoder_path = "artifacts/label_encoder.pkl"

    def predict(self, input_df):
        try:
            with open(self.model_path, "rb") as f:
                model = pickle.load(f)

            with open(self.encoder_path, "rb") as f:
                encoder = pickle.load(f)

            prediction = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]

            risk_level = encoder.inverse_transform([prediction])[0]
            confidence = float(max(probabilities)) * 100

            return risk_level, round(confidence, 2)

        except Exception as e:
            raise CustomException(e, sys)
