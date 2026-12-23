import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report


MODEL_VERSION = "v3.0"
DATA_PATH = "titanic_train.csv"
MODEL_PATH = "model.pkl"

EXPERIMENT_NAME = "titanic-classification"
REGISTERED_MODEL_NAME = "TitanicClassifier"

# MLflow Service Kubernetes
MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES].copy()
    y = df["Survived"]

    age_median = X["Age"].median()
    X["Age"] = X["Age"].fillna(age_median)

    X = pd.get_dummies(X, columns=["Sex"], dtype=int)
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"Model version: {MODEL_VERSION}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1: {f1:.4f}")
    print(classification_report(y_test, predictions))

    artifact = {
        "model": model,
        "age_median": age_median,
        "feature_columns": feature_columns,
        "model_version": MODEL_VERSION,
        "variant": "titanic"
    }

    joblib.dump(artifact, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    signature = infer_signature(
        X_test,
        model.predict(X_test)
    )

    input_example = X_test.head(5)

    with mlflow.start_run(run_name="titanic-logistic-regression"):

        mlflow.log_params({
            "model": "LogisticRegression",
            "model_version": MODEL_VERSION,
            "max_iter": 1000,
            "test_size": 0.2,
            "random_state": 42,
            "features": FEATURES,
            "age_median": float(age_median)
        })

        mlflow.log_metrics({
            "accuracy": accuracy,
            "f1": f1
        })

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            signature=signature,
            input_example=input_example
        )

    print(f"Registered model: {REGISTERED_MODEL_NAME}")


if __name__ == "__main__":
    main()