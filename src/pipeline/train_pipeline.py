import pandas as pd
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation

train_path, test_path = DataIngestion().initiate_data_ingestion()

X_train, y_train, X_test, y_test = (
    DataTransformation().initiate_data_transformation(
        train_path, test_path
    )
)

print("Transformed training shape:", X_train.shape)
print("Transformed test shape:", X_test.shape)

import pickle

with open("artifacts/preprocessor.pkl", "rb") as f:
    reloaded = pickle.load(f)

print("Preprocessor reloaded successfully")
print(type(reloaded))

sample = reloaded.transform(
    pd.read_csv(test_path).drop(columns=["Accident_Risk", "Timestamp"]).head(1)
)

print("Transformed sample shape:", sample.shape)
