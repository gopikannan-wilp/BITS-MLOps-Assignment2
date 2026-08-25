import io, os, time, logging
from collections import Counter
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import PlainTextResponse
from PIL import Image
import torch
from torch import nn
from torchvision import transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log=logging.getLogger("cats-dogs-api")
app=FastAPI(title="Cats vs Dogs MLOps API", version="1.0.0")
COUNTERS=Counter(); LATENCY_SUM=0.0

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__(); self.features=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((1,1))); self.classifier=nn.Linear(64,2)
    def forward(self,x): return self.classifier(self.features(x).flatten(1))

MODEL_PATH=os.getenv("MODEL_PATH","models/cats_dogs_cnn.pt")
model=None; classes=["cat","dog"]
transform=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor()])

def load_model():
    global model, classes
    if not os.path.exists(MODEL_PATH): return
    ckpt=torch.load(MODEL_PATH,map_location="cpu",weights_only=False); model=SimpleCNN(); model.load_state_dict(ckpt["model_state"]); model.eval(); classes=ckpt.get("classes",classes)
load_model()

@app.get("/health")
def health(): return {"status":"ok","model_loaded":model is not None}

@app.post("/predict")
async def predict(file: UploadFile=File(...)):
    global LATENCY_SUM
    start=time.perf_counter(); COUNTERS["requests_total"]+=1
    if model is None: raise HTTPException(503,"Model artifact not available")
    try:
        img=Image.open(io.BytesIO(await file.read())).convert("RGB"); x=transform(img).unsqueeze(0)
        with torch.no_grad(): probs=torch.softmax(model(x),dim=1)[0]
        idx=int(torch.argmax(probs)); result={"label":classes[idx],"probabilities":{classes[i]:round(float(probs[i]),6) for i in range(len(classes))}}
        COUNTERS["predictions_total"] += 1
        elapsed = time.perf_counter() - start
        log.info(
            "prediction label=%s latency_seconds=%.6f",
            result["label"],
            elapsed
        )
        return result
    except Exception as e:
        COUNTERS["errors_total"]+=1; raise HTTPException(400,f"Invalid image: {e}")
    finally:
        LATENCY_SUM += time.perf_counter()-start

@app.get("/metrics",response_class=PlainTextResponse)
def metrics():
    avg=LATENCY_SUM/max(1,COUNTERS["requests_total"])
    return f"requests_total {COUNTERS['requests_total']}\npredictions_total {COUNTERS['predictions_total']}\nerrors_total {COUNTERS['errors_total']}\naverage_latency_seconds {avg:.6f}\n"
