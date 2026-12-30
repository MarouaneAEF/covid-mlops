
import mlflow
from covid_mlops.predict import predict
import os 
from dotenv import load_dotenv
import bentoml
from pathlib import Path
from bentoml.exceptions import InvalidArgument

load_dotenv()

API_ADDRESS = os.environ["API_ADDRESS"]

@bentoml.service
class CovidService:
    def __init__(self):
        mlflow.set_tracking_uri(API_ADDRESS)
        self.model = mlflow.pytorch.load_model("models:/covid-resnet50@champion")
        print("model loaded")
    @bentoml.api
    def predict(self, image: Path, mask: Path):
        try:
            prob = predict(self.model, image, mask)
        except OSError:
            raise InvalidArgument("files are not images. Try with .png files")
        return {"covid_probabilility": prob}
    