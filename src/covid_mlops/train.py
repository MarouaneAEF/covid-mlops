
import pandas as pd 
import torch 
from torchvision.models import resnet50
import torch.nn as nn
from pathlib import Path 
from torch.utils.data import Dataset, DataLoader
from covid_mlops.preprocessing import preprocess
from covid_mlops.models.resnet import build_model
import yaml

with open("params.yaml") as f:
    params = yaml.safe_load(f)["train"]
torch.manual_seed(42)

class XrayDataset(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)              

    def __getitem__(self, i):
        ligne = self.df.iloc[i]
        image = preprocess(ligne.image_path, ligne.mask_path)             
        label = int(ligne.label == "COVID") 
        return image, label

dataset = XrayDataset("data/splits/train.csv")
dataset.df = dataset.df.sample(params["sample_size"], random_state=42)
dataloader = DataLoader(dataset, params["batch_size"], shuffle=True)
# Start from ImageNet weights
state = resnet50(weights="IMAGENET1K_V1").state_dict()
state["conv1.weight"] = state["conv1.weight"].sum(dim=1, keepdim=True)  # 3 channels -> 1
del state["fc.weight"], state["fc.bias"]                                # 1000 classes, not ours

model = build_model()
model.load_state_dict(state, strict=False)
for item in model.parameters():
    item.requires_grad = False
for item in model.fc.parameters():
    item.requires_grad = True

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), params["lr"], momentum=0.9)

for epoch in range(params["epochs"]):
    model.eval()
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch}: loss {loss.item():.3f}")

torch.save(model.state_dict(), "models/resnet50_best.pth")