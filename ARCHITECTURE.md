# Architecture: COVID detection on chest X-rays

This document holds the technical decisions of the project and the completion criteria of each step.

## 1. Starting point (reviewed on 2026-12-17)

All paths are relative to `~/Documents/04_Projets/Covid/`.

- **Dataset**: `projet_covid/COVID-19_Radiography_Dataset/` (1.5 GB). Kaggle COVID-19 Radiography images with lung masks, in four classes. Images per class: COVID 5,818, Lung_Opacity 6,012, Normal 10,192, Viral Pneumonia 1,345.
- **Model**: `projet_covid/archive/SEP25_BMLE_Covid19/models/best_model_resnet50-marouane.pth`. A ResNet50 with a one-channel input and two outputs (non-COVID, COVID).
- **PyTorch code**: `projet_covid/archive/SEP25_BMLE_Covid19/src/features/`.
- **Former team repository**: `sep25_bmle_mlops_covid19/`. A full MLOps stack built around a TensorFlow model. Used as a reference only.

### Issues to avoid

1. **Data leakage**: in `projet_covid/training_utils.py`, the training and validation sets are the same 21,163 images. The archived version uses an 80/20 split but has no frozen test set.
2. **Mixed sources**: the COVID folder holds 3,616 Kaggle images and about 2,200 images from another dataset. The model could learn the source instead of the disease. Only Kaggle images are kept.
3. **No model contract**: the checkpoint contains weights only. Preprocessing, decision threshold and data version are not recorded.
4. **Committed secrets**: the team repository contains `.htpasswd` and a TLS private key.

## 2. Model contract

Tested on 2026-12-17 on an Apple M3 with PyTorch 2.6 (CPU and MPS).

```python
model = torchvision.models.resnet50(weights=None)
model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)  # one grayscale channel
model.fc = nn.Linear(2048, 2)                        # 0 = non-COVID, 1 = COVID
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
model.eval()
```

**Input**

1. Convert the image to grayscale and resize it to 299×299 (bilinear).
2. Resize the lung mask to 299×299 (nearest neighbour), binarize it with `> 0`, and multiply it with the image.
3. Divide pixels by 255. **Do not apply `Normalize`**: with `(x - 0.5) / 0.5`, the model predicts COVID for every image.
4. Build a `[N, 1, 299, 299]` tensor.

**Output**: `softmax(dim=1)[:, 1]` is the COVID probability.

**Reference results** on 600 random Kaggle images at threshold 0.5: AUC 0.999, COVID recall 0.987, COVID precision 0.949. Latency is about 32 ms per image on MPS. These scores are optimistic, because the images were probably used for training.

**Limitation**: the model needs a lung mask. Without it, the mean COVID probability on normal X-rays rises from 0.00 to 0.49 (15 images).

## 3. Decisions (2026-12-18)

- **MLOps first**: start from the existing ResNet50.
- **V1**: the API receives two files, the image and its lung mask.
- **V2**: a U-Net predicts the mask, so the API only needs the image.
- **Storage**: DagsHub is the DVC remote. MLflow artifacts are stored in a Docker volume.
- **Database**: PostgreSQL stores image metadata and predictions. Image files are never stored in the database.
- **Environment**: uv, with `pyproject.toml` and `uv.lock`.
- **Language**: code, comments, documentation and commit messages are in English.

## 4. Target architecture

```
 TRAINING (started by Airflow)

   DagsHub ──dvc pull──▶ prepare ─▶ split ─▶ train ─▶ evaluate ──▶ MLflow
   (images)              └────────── dvc.yaml ──────────────┘     (runs, registry)
                                                                        │
 SERVING                                                                │ @champion
                                                                        ▼
   Streamlit ──▶ Nginx ──┬── default ───────▶ API v1, FastAPI (3 replicas)
                 (HTTPS) └── debug header ──▶ API v2, BentoML

 MONITORING

   Nginx + APIs ──metrics──▶ Prometheus ──▶ Grafana

 SUPPORT

   GitHub Actions: tests on every push        Cron: nightly MLflow backup
```

### Target layout

Folders are created only when a step needs them.

```
file_rouge/
├── data/
│   ├── raw/               # Kaggle images, tracked by DVC
│   ├── processed/         # resized and masked images, tracked by DVC
│   └── splits/            # frozen train.csv, val.csv, test.csv
├── src/covid_mlops/
│   ├── data/              # dataset, preprocessing, split
│   ├── models/            # ResNet50 definition and checkpoint loading
│   ├── api/               # FastAPI application
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
├── scripts/               # Bash scripts
├── airflow/dags/
├── deployments/           # Nginx, Prometheus, Grafana
├── .github/workflows/
├── docker-compose.yml
├── dvc.yaml
├── params.yaml
├── pyproject.toml
├── uv.lock
└── Makefile
```

## 5. Steps

1. **Project skeleton**: Git, uv, `.gitignore`, `.env`, Makefile, Bash scripts with logs.
   Done when: the package can be imported and a test loads the ResNet50.
2. **Tests and CI**: pytest and GitHub Actions. After step 7, add test containers for authentication, authorization and content.
   Done when: tests pass on every push.
3. **Online data**: DVC and DagsHub for the images and the checkpoint, PostgreSQL for the image metadata.
   Done when: `dvc pull` restores the files in a fresh clone, and the `images` table has one row per Kaggle image.
4. **Frozen split**: `train.csv`, `val.csv`, `test.csv`, with settings in `params.yaml`.
   Done when: the sets share no image and every run gives the same result.
5. **MLflow**: tracking server, experiments, runs, artifacts and registry.
   Done when: the ResNet50 is registered as version 1 with the `@champion` alias.
6. **DVC pipeline**: prepare → split → train → evaluate. Training only updates the last layer (`fc`).
   Done when: `dvc repro` registers version 2 in MLflow.
7. **API v1 with FastAPI**: Pydantic, error handling, JWT, Dockerfile, Compose.
   Done when: `/predict` answers from Docker with an image and its mask.
8. **API v2 with BentoML**: service, JWT middleware, `bentofile.yaml`, containerized bento.
   Done when: it accepts the same input as v1 and returns extra debug information.
9. **Airflow**: FileSensor, TaskGroup, XCom, branching, trigger rules, retries, pool, Variables.
   Done when: new images trigger the pipeline, and a model is promoted only if it is better.
10. **Nginx and Streamlit**: reverse proxy, 3 replicas of v1, HTTPS, rate limiting, v1/v2 A/B testing by header, Basic authentication on admin pages.
    Done when: a curl script checks every feature.
11. **Monitoring**: Prometheus, Grafana, Nginx exporter, API metrics.
    Done when: a dashboard shows traffic, errors, latency and predicted scores.
12. **Cron**: nightly MLflow backup with a Bash script.
    Done when: a dated backup is created and a restore test succeeds.

**Evaluation warning**: the images used to train the ResNet50 are not known for certain, so its score on `test.csv` is optimistic. Version 2 starts from the same weights and inherits this bias. Comparing both versions validates the MLOps workflow, not the medical quality.

## 6. Later

**Lung segmentation with a U-Net**

- Train it on the 21,165 Kaggle image/mask pairs.
- Use the same `test.csv` as the classifier, to avoid leakage across the two models.
- Measure Dice and IoU, then compare the ResNet50 scores with Kaggle masks and with predicted masks.
- Register it in MLflow as a separate model.

**Drift detection** with Evidently, as an extension of the monitoring step.
