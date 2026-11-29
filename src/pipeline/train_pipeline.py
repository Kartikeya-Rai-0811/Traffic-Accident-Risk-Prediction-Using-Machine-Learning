from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


if __name__ == "__main__":

    train_path, test_path = DataIngestion().initiate_data_ingestion()

    X_train, y_train, X_test, y_test = (
        DataTransformation().initiate_data_transformation(
            train_path, test_path
        )
    )

    print("Transformed training shape:", X_train.shape)
    print("Transformed test shape:", X_test.shape)

    trainer = ModelTrainer()

    print("\nModel Comparison (5-Fold CV AUC):")

    scores = trainer.evaluate_models(train_path)

    best_model, encoder, best_name, best_cv_auc = (
        trainer.tune_best_model(train_path, scores)
    )

    test_auc = trainer.evaluate_best_model(
        test_path, best_model, encoder
    )

    trainer.save_model(best_model, encoder)

    print("\nFinal Model:", best_name)
    print("Best CV AUC:", round(best_cv_auc, 4))
    print("Final Test AUC:", round(test_auc, 4))
    print("CV-Test AUC Gap:", round(best_cv_auc - test_auc, 4))

    print("\nTraining pipeline completed successfully")
