import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from src.logger import logging
from src.exception import CustomException


def load_raw_data(path: str) -> pd.DataFrame:
    try:
        logging.info("Loading Traffic Accident Risk dataset")
        df = pd.read_csv(path)
        logging.info(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns")
        return df

    except Exception as e:
        raise CustomException(e, sys)


class DataIngestion:
    def __init__(self):
        self.raw_data_path = os.path.join("artifacts", "raw.csv")
        self.train_data_path = os.path.join("artifacts", "train.csv")
        self.test_data_path = os.path.join("artifacts", "test.csv")

    def initiate_data_ingestion(self):
        try:
            logging.info("Starting data ingestion")

            df = load_raw_data("data/raw/traffic_accident_risk.csv")

            df = df.drop_duplicates().reset_index(drop=True)

            os.makedirs(os.path.dirname(self.raw_data_path), exist_ok=True)

            df.to_csv(self.raw_data_path, index=False, header=True)

            logging.info("Splitting data into train and test sets")

            train_set, test_set = train_test_split(
                df,
                test_size=0.2,
                random_state=42,
                stratify=df["Accident_Risk"]
            )

            train_set.to_csv(self.train_data_path, index=False, header=True)
            test_set.to_csv(self.test_data_path, index=False, header=True)

            logging.info("Data ingestion completed")

            return self.train_data_path, self.test_data_path

        except Exception as e:
            raise CustomException(e, sys)
