# Imports librairies
#from mlflow import MlflowClient
from covid_mlops.models.resnet import load_model 
import mlflow
import numpy as np
import yaml 
import json

with open("params.yaml") as f:
    config = yaml.safe_load(f)
params = {**config["register"], **config["train"]}

# Set tracking experiment
mlflow.set_tracking_uri("http://localhost:8080")

# Define experiment name, run name and artifact_path name
mlflow.set_experiment("covid-resnet50")
run_name = "resnet50-pipeline"

model = load_model("models/resnet50_best.pth")

with open("metrics.json", "r") as f:
    metrics = json.load(f)

# Store information in tracking server
with mlflow.start_run(run_name=run_name) as run:
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    mlflow.pytorch.log_model(
    model,
    name="model",
    registered_model_name="covid-resnet50",
    input_example=np.zeros((2, 1, 299, 299), dtype="float32"),
)
