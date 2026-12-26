import pandas as pd 
from covid_mlops.predict import predict
from covid_mlops.models.resnet import load_model
import numpy as np 
from sklearn.metrics import recall_score, precision_score, roc_auc_score

def evaluate(model, csv_path):

    df = pd.read_csv(csv_path, sep=",")
    samples = df#.sample(100, random_state=42)
    probs = []
    responses = []
    for ligne in samples.itertuples():
        prob = predict(model,ligne[1], ligne[2])
        probs.append(prob)
        if ligne.label == "COVID":
            response = 1
        else:
            response = 0
        responses.append(response)

    probs = np.array(probs)
    predictions = (probs > .5).astype(int)

    recall = recall_score(responses, predictions)
    precision = precision_score(responses, predictions)
    roc_auc = roc_auc_score(responses, probs)

    return {"recall": recall,
            "precision": precision,
            "roc_auc": roc_auc}



if __name__ == "__main__":

    model = load_model("models/resnet50_best.pth")
    results = evaluate(model, "data/splits/test.csv")
    print(results)
    
    import json
    
    
    with open("metrics.json", "w") as f:
        json.dump(results, f, indent=2)




