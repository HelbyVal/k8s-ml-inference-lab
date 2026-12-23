
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report


MODEL_VERSION = "v3.0"
DATA_PATH = "data_train.csv"
MODEL_PATH = "model.pkl"

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]


def main():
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

    print(f"Model version: {MODEL_VERSION}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"F1: {f1_score(y_test, predictions):.4f}")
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


if __name__ == "__main__":
    main()
