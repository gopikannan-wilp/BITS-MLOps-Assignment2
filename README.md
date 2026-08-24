# BITS Pilani - MLOps Assignment 2
## End-to-End Cats vs Dogs Classification MLOps Pipeline

### Objective
Build, version, track, package, containerize, continuously integrate, deploy, and monitor a binary image classifier for a pet adoption platform.

### Architecture
Developer -> Git/GitHub -> GitHub Actions CI -> pytest -> Docker build -> GHCR -> GitHub Actions CD -> Kubernetes -> FastAPI -> /health, /predict, /metrics

Data path: Kaggle Cats & Dogs -> DVC -> 224x224 RGB preprocessing -> 80/10/10 train/val/test -> augmentation -> SimpleCNN -> MLflow -> PyTorch artifact -> FastAPI.

### Rubric mapping
| Module | Evidence |
|---|---|
| M1 Model development | `src/train.py`, `scripts/prepare_data.py`, `dvc.yaml`, MLflow logging, model + metrics + plots |
| M2 Packaging | `app/main.py`, `requirements.txt`, `Dockerfile`, `docker-compose.yml` |
| M3 CI | `tests/`, `.github/workflows/ci-cd.yml`, GHCR publishing |
| M4 CD | `k8s/deployment.yaml`, CD job, `scripts/smoke_test.sh` |
| M5 Monitoring | request logging, `/metrics`, latency/count/error counters, final evidence checklist |

## 1. Dataset setup
Download the Kaggle Cats and Dogs dataset and place images beneath `data/raw/`. The preprocessing script supports common `cat*.jpg` / `dog*.jpg` or Cats/Dogs folder layouts.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

dvc init
dvc add data/raw
git add data/raw.dvc .gitignore
python scripts/prepare_data.py
```

Preprocessing standardizes every valid image to RGB 224x224 and creates `train`, `val`, `test` folders with approximately 80/10/10 split.

## 2. Train and track with MLflow
```bash
mlflow ui --host 0.0.0.0 --port 5000 &
python src/train.py
```

Logged information includes learning rate, epochs, batch size, image size, model name, per-epoch loss/validation accuracy, test accuracy/precision/recall/F1, confusion matrix, training curve, and the PyTorch model.

## 3. Run tests
```bash
pytest -q
```

Tests cover image resizing/RGB conversion and the inference model's two-class output shape.

## 4. Run API locally
```bash
uvicorn app.main:app --reload --port 8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -F "file=@sample.jpg"
curl http://localhost:8000/metrics
```

Example prediction response:
```json
{"label":"dog","probabilities":{"cat":0.083421,"dog":0.916579}}
```

## 5. Docker
```bash
docker build -t cats-dogs-mlops:latest .
docker run --rm -p 8000:8000 cats-dogs-mlops:latest
curl http://localhost:8000/health
```

Alternative:
```bash
docker compose up --build
```

## 6. DVC pipeline
```bash
dvc repro
```
This reproduces preprocessing and training while tracking the model output and test metrics.

## 7. CI/CD
On pull requests the GitHub Actions pipeline checks out code, installs pinned dependencies, runs pytest, and builds the Docker image. On pushes to `main`, it additionally publishes immutable-SHA and `latest` tags to GitHub Container Registry.

The deploy job uses a `KUBE_CONFIG` GitHub secret, replaces the manifest image with the new SHA-tagged image, applies the Kubernetes Deployment + Service, waits for rollout completion, and executes a smoke test. This gives a simple GitOps-style main-branch deployment flow.

### GitHub secret required
`KUBE_CONFIG`: base64-encoded kubeconfig for the target minikube/kind/microk8s or other Kubernetes environment accessible to the runner.

## 8. Kubernetes deployment
For manual demonstration replace `ghcr.io/OWNER/REPO:latest` in `k8s/deployment.yaml`, then:
```bash
kubectl apply -f k8s/deployment.yaml
kubectl rollout status deployment/cats-dogs-api
kubectl port-forward svc/cats-dogs-service 8000:80
./scripts/smoke_test.sh
```

## 9. Monitoring and logging
The FastAPI service logs each prediction without recording uploaded image content. `/metrics` exposes:
- `requests_total`
- `predictions_total`
- `errors_total`
- `average_latency_seconds`

For post-deployment model-performance evidence, send a small labeled test batch, save predicted labels, compare with true labels, and calculate accuracy/F1. A screenshot/table of the batch should be included in the submission report.

## 10. Evidence/screenshots to capture
1. Git repository + DVC tracking.
2. Dataset split folders.
3. MLflow experiment list and one run showing params/metrics.
4. MLflow confusion matrix/training curve artifacts.
5. `pytest` passing.
6. Docker image build.
7. Local `/health` and `/predict` response.
8. GitHub Actions CI success.
9. GHCR published image/tag.
10. Kubernetes pods/service and rollout.
11. Smoke test success.
12. `/metrics` output and application logs.
13. Small post-deployment labeled evaluation batch.

## 11. <5 minute demonstration script
**0:00-0:35 - Problem and repository**: Explain Cats vs Dogs pet-adoption classifier, show source structure, Git and DVC.

**0:35-1:15 - Model + MLflow**: Show preprocessing 224x224, 80/10/10 split, augmentation, SimpleCNN, then MLflow params, metrics, confusion matrix and model artifact.

**1:15-2:00 - Tests + FastAPI**: Run `pytest -q`; call `/health`; submit an image to `/predict`; show probabilities.

**2:00-2:35 - Docker**: Show Dockerfile, image build/container, and health/prediction from container.

**2:35-3:30 - CI**: Push a small README/code change; show Actions checkout -> dependencies -> tests -> Docker build -> GHCR publish.

**3:30-4:20 - CD/Kubernetes**: Show Deployment/Service YAML, automatic rollout and `kubectl get pods,svc`; show smoke-test result.

**4:20-4:50 - Monitoring**: Call predictions, show logs and `/metrics` request count/latency; show small labeled post-deploy result set.

**4:50-5:00 - Close**: State that code, DVC/CI/CD/Docker/Kubernetes configuration and trained artifact are included in the final ZIP.

## Submission note
Do not commit the full Kaggle dataset to ordinary Git. Store it using DVC (with a configured remote where applicable). Include the trained `.pt` model in the final academic ZIP if required by the evaluator; GitHub can keep it in a release/object store/DVC depending on size.
