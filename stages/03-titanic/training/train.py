import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report
from mlflow.models import infer_signature


MODEL_VERSION = "v4.0"
DATA_PATH = "titanic_train.csv"

EXPERIMENT_NAME = "titanic-classification"
REGISTERED_MODEL_NAME = "TitanicClassifier"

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

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"Model: RandomForestClassifier")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1: {f1:.4f}")
    print(classification_report(y_test, predictions))

    signature = infer_signature(
        X_test,
        model.predict(X_test)
    )

    with mlflow.start_run(run_name="titanic-random-forest"):

        mlflow.log_params({
            "model": "RandomForestClassifier",
            "model_version": MODEL_VERSION,
            "n_estimators": 200,
            "max_depth": 8,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "random_state": 42,
            "test_size": 0.2,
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
            input_example=X_test.head(5)
        )

    print(f"Registered model: {REGISTERED_MODEL_NAME}")


if __name__ == "__main__":
    main()