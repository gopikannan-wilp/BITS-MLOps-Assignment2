import random
import os
import json
import mlflow
import mlflow.pytorch
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

DATA_DIR = os.getenv("DATA_DIR", "data/processed")
MODEL_DIR = "models"
ARTIFACT_DIR = "artifacts"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(64, 2)
    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.classifier(x)


def make_loaders():
    train_tf = transforms.Compose([
        transforms.Resize((224,224)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10), transforms.ToTensor()
    ])
    eval_tf = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
    train_ds = datasets.ImageFolder(f"{DATA_DIR}/train", transform=train_tf)
    val_ds = datasets.ImageFolder(f"{DATA_DIR}/val", transform=eval_tf)
    test_ds = datasets.ImageFolder(f"{DATA_DIR}/test", transform=eval_tf)
    return (DataLoader(train_ds, batch_size=32, shuffle=True),
            DataLoader(val_ds, batch_size=32),
            DataLoader(test_ds, batch_size=32), train_ds.classes)


def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y in loader:
            x=x.to(device); out=model(x); pred=out.argmax(1).cpu()
            ys.extend(y.tolist()); ps.extend(pred.tolist())
    return ys, ps


def main():
    random.seed(42)
    torch.manual_seed(42)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(42)

    epochs = int(os.getenv("EPOCHS", "5")); lr=float(os.getenv("LR", "0.001"))
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Using device: {device}")
    train_loader, val_loader, test_loader, classes = make_loaders()
    model=SimpleCNN().to(device); opt=torch.optim.Adam(model.parameters(), lr=lr); loss_fn=nn.CrossEntropyLoss()
    mlflow.set_experiment("cats-dogs-classification")
    train_losses=[]; val_accs=[]
    with mlflow.start_run():
        mlflow.log_params({
            "epochs": epochs,
            "lr": lr,
            "batch_size": 32,
            "image_size": 224,
            "model": "SimpleCNN",
            "device": device,
            "seed": 42
        })
        for epoch in range(epochs):
            model.train(); running=0.0
            for x,y in train_loader:
                x,y=x.to(device),y.to(device); opt.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); opt.step(); running += loss.item()
            avg=running/max(1,len(train_loader)); train_losses.append(avg)
            vy,vp=evaluate(model,val_loader,device); vacc=accuracy_score(vy,vp); val_accs.append(vacc)
            mlflow.log_metrics({"train_loss":avg,"val_accuracy":vacc}, step=epoch)
        ty,tp=evaluate(model,test_loader,device)
        metrics={"accuracy":accuracy_score(ty,tp),"precision":precision_score(ty,tp,average="weighted",zero_division=0),"recall":recall_score(ty,tp,average="weighted",zero_division=0),"f1":f1_score(ty,tp,average="weighted",zero_division=0)}
        mlflow.log_metrics({f"test_{k}":v for k,v in metrics.items()})
        torch.save({"model_state":model.state_dict(),"classes":classes}, f"{MODEL_DIR}/cats_dogs_cnn.pt")
        with open(f"{ARTIFACT_DIR}/metrics.json","w") as f: json.dump(metrics,f,indent=2)
        cm=confusion_matrix(ty,tp)
        plt.figure(); plt.imshow(cm); plt.title("Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("True")
        plt.xticks([0,1],classes); plt.yticks([0,1],classes); plt.colorbar(); plt.tight_layout(); plt.savefig(f"{ARTIFACT_DIR}/confusion_matrix.png"); plt.close()
        plt.figure(); plt.plot(train_losses,label="train loss"); plt.plot(val_accs,label="val accuracy"); plt.legend(); plt.tight_layout(); plt.savefig(f"{ARTIFACT_DIR}/training_curves.png"); plt.close()
        mlflow.log_artifacts(ARTIFACT_DIR)
        mlflow.pytorch.log_model(model, "model")
        print(metrics)
if __name__ == "__main__": main()
