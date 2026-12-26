
from covid_mlops import preprocessing
from covid_mlops.models.resnet import load_model 
import torch 


def predict(model, image_path, mask_path):

    
    masked_data = preprocessing.preprocess(image_path, mask_path)
    with torch.no_grad():
        predictions = model(masked_data.unsqueeze(0))  # no computation graph built
    out = torch.softmax(predictions, dim=1)
    prob = out[0, 1].item()
    return prob



if __name__ == "__main__":

    image_path, mask_path = "data/raw/COVID/images/COVID-3615.png", "data/raw/COVID/masks/COVID-3615.png"
    image_path, mask_path = "data/raw/COVID/images/COVID-3615.png", "data/raw/COVID/masks/COVID-3615.png"
    
    import mlflow

    mlflow.set_tracking_uri("http://localhost:8080")
    model = mlflow.pytorch.load_model("models:/covid-resnet50@champion")
    
    prob = predict(model, image_path, mask_path)
    print(f"prob: {prob}")
    


