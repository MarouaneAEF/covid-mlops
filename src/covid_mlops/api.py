from fastapi import FastAPI, UploadFile, HTTPException
from contextlib import asynccontextmanager
import mlflow
from covid_mlops.predict import predict



@asynccontextmanager
async def lifespan(app):

    mlflow.set_tracking_uri("http://localhost:8080")
    model = mlflow.pytorch.load_model("models:/covid-resnet50@champion")
    app.state.model = model
    print("model loaded")
    yield 
    
app = FastAPI(lifespan=lifespan)

@app.get("/health")
def check_api():
    return {"status": "ok"}

@app.post("/predict")
def get_predictions(image: UploadFile, mask: UploadFile):
    model = app.state.model
    
    try:
        probs = predict(model, image.file, mask.file)
    except OSError:
        raise HTTPException(status_code=400, detail="files are not images. Try with .png files")

    
    return {"covid_probability": probs}

