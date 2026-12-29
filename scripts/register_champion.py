"""Register the original model (resnet50.pth). Run once, on a fresh install.

The model trained by the DVC pipeline is registered by register_model.py.
"""

from covid_mlops.models.resnet import load_model 
from covid_mlops.evaluate import evaluate 
import mlflow
import numpy as np
# Set tracking experiment
mlflow.set_tracking_uri("http://localhost:8080")

# Define experiment name, run name and artifact_path name
mlflow.set_experiment("covid-resnet50")
run_name = "resnet50-v1"

params = {
    "architecture": "resnet50",
    "image_size": 299,
    "pixel_scaling": "divided by 255",
    "lung_mask": True,
}

model = load_model("models/resnet50.pth")
metrics = evaluate(model, "data/splits/test.csv")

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