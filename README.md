# COVID detection on chest X-rays

Give this API a chest X-ray and its lung mask, and it returns the probability that the patient has COVID.

The goal is to deliver a complete project, end to end: from versioned data to a model served by an API that someone else can actually run. The model itself, a ResNet50, came from an earlier project of mine. The work here is everything around it: versioning the data, tracking experiments, automating the training, and serving the model.

**This is not a medical tool.** Please don't use it to make decisions about real patients.

## Where the project stands

Working today:

- X-rays and model weights are versioned with DVC. My own copy is on a private DagsHub repository.
- The train/validation/test split is frozen. Duplicate images are removed first, so the same X-ray can't end up in two sets.
- Runs, metrics and model versions are tracked in MLflow.
- A DVC pipeline splits, trains, evaluates and registers a model.
- Two APIs run in Docker and serve whichever model carries the `champion` alias in MLflow. The first one uses FastAPI. The second uses BentoML and asks for a token.
- `make up` builds both images and starts everything.
- GitHub Actions runs the tests on every push. For now there is a single test, on the model's output shape.

Next: Airflow, Nginx with a small Streamlit page, then monitoring. The full plan and the reasons behind it are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Run it

You need Docker, [uv](https://docs.astral.sh/uv/) and about 15 GB of free disk space. No account or token is required.

**1. Get the code and create your settings**

```bash
git clone https://github.com/MarouaneAEF/covid-mlops.git
cd covid-mlops
cp .env.example .env
```

Open `.env` and choose a PostgreSQL user, password and database name. Then set the two MLflow addresses:

```
MLFLOW_TRACKING_URI=http://mlflow:8080
API_ADDRESS=http://localhost:8080
```

Both point to MLflow. The first is used by the APIs inside Docker, the second when you run one directly on your machine.

Finally, choose the login for the BentoML API: `API_USERNAME`, `API_PASSWORD` and `JWT_SECRET_KEY`, which signs the tokens. This command gives you a good key:

```bash
openssl rand -hex 32
```

**2. Download the images and the model**

The X-rays belong to their authors, so you get them from Kaggle rather than from me (about 800 MB). The model comes from this repository's [v1.0 release](https://github.com/MarouaneAEF/covid-mlops/releases/tag/v1.0).

```bash
uv sync
curl -L -o radiography.zip https://www.kaggle.com/api/v1/datasets/download/tawsifurrahman/covid19-radiography-database
unzip -q radiography.zip -d data
mv data/COVID-19_Radiography_Dataset data/raw
curl -L -o models/resnet50.pth https://github.com/MarouaneAEF/covid-mlops/releases/download/v1.0/resnet50.pth
rm radiography.zip
```

Then check that you have exactly the same files as I do:

```bash
uv run dvc commit data/raw.dvc models/resnet50.pth.dvc
git status --short data models
```

The first command hashes your files and adds them to your local DVC cache. If it asks you to confirm a change, or if the second one prints anything, your files are different from mine.

**3. Register the model**

MLflow starts empty, so the API has nothing to load yet.

```bash
docker compose up -d mlflow
uv run python scripts/register_champion.py
```

The script scores the model on the test set before registering it, which takes about five minutes.

Then open http://localhost:8080, go to **Models > covid-resnet50**, and add the alias `champion` to version 1. The APIs won't start without it.

**4. Start everything**

```bash
make up
```

The first build takes a few minutes, mostly to install PyTorch, and the two images take about 5 GB. Use `make up` rather than `docker compose up`: the BentoML image is built by BentoML, so Compose alone can't create it.

The APIs load the model when they start, so give them a minute or two before the first request.

## Try it

### FastAPI, port 8000

```bash
curl -F "image=@data/raw/COVID/images/COVID-2087.png" \
     -F "mask=@data/raw/COVID/masks/COVID-2087.png" \
     http://localhost:8000/predict
```

You should get something very close to:

```json
{"covid_probability": 0.9755}
```

You can also upload files from your browser at http://localhost:8000/docs.

### BentoML, port 3000

This one needs a token. Ask for it with the login from your `.env`:

```bash
source .env
TOKEN=$(curl -sS -H "Content-Type: application/json" \
     -d "{\"credentials\": {\"username\": \"$API_USERNAME\", \"password\": \"$API_PASSWORD\"}}" \
     http://localhost:3000/login | uv run python -c "import json, sys; print(json.load(sys.stdin)['token'])")
```

Then send it with the X-ray:

```bash
curl -H "Authorization: Bearer $TOKEN" \
     -F "image=@data/raw/COVID/images/COVID-2087.png" \
     -F "mask=@data/raw/COVID/masks/COVID-2087.png" \
     http://localhost:3000/predict
```

```json
{"covid_probability": 0.9755, "prediction": "COVID", "model_version": "1"}
```

The prediction is `COVID` from 0.5 upwards. A token lasts one hour. Without one, you get a 401.

### Use the right mask

Watch out for one thing: an image and its mask have the same file name. If you send the wrong mask, the APIs don't complain, they just give a wrong answer. I once got 0.07 instead of 0.98 for this patient because of a one-digit typo.

## Results

Measured on 3,167 test X-rays, 536 of them COVID, with a threshold of 0.5:

| Model | Recall | Precision | AUC |
|---|---|---|---|
| `resnet50.pth`, the current champion | 0.957 | 0.929 | 0.995 |
| Trained by the pipeline on 320 X-rays | 0.752 | 0.266 | 0.733 |

Take the first row with caution. I can't tell exactly which images this model was trained on, so it has probably seen some of the test set.

The second row is a trial run. Its purpose was to check that the pipeline works from end to end, not to get a good model.

I look at recall first: sending a sick patient home is worse than a false alarm.

## Work on it

```bash
uv run pytest                                        # tests
uv run uvicorn covid_mlops.api:app --reload          # FastAPI without Docker (stop the covid-api container first)
uv run bentoml serve covid_mlops.service:CovidPredictorService --port 3002   # BentoML without Docker
uv run dvc repro                                     # rerun the pipeline stages that changed
```

On a fresh clone, `dvc repro` trains a model, because the one produced by my last run isn't published. Training settings are in `params.yaml`. The pipeline registers each new model in MLflow, but it never moves the `champion` alias. That stays a manual decision.

If you need to redo the split, note that it reads the image list from PostgreSQL. The table has to be created by hand before running `scripts/full_db.py`.

## Known limits

- The model needs a lung mask, and a new X-ray doesn't come with one. A U-Net should produce it later.
- There is no HTTPS yet, and the FastAPI version has no authentication. Don't expose either API to the Internet.
- The APIs read the `champion` alias only when they start. After moving it, restart them.

## Data

The images come from the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database), created by researchers from Qatar University and the University of Dhaka with their collaborators. Its authors ask that these papers be cited:

- M.E.H. Chowdhury et al., "Can AI help in screening Viral and COVID-19 pneumonia?", IEEE Access, vol. 8, 2020, pp. 132665-132676.
- T. Rahman et al., "Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images", arXiv:2012.02238, 2020.
