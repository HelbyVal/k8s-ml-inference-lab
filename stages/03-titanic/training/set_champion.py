import sys
from mlflow.tracking import MlflowClient

version = sys.argv[1]

client = MlflowClient("http://127.0.0.1:5000")
client.set_registered_model_alias(
    "TitanicClassifier", "champion", version
)

print(f"champion → version {version}")
