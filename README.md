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
- A FastAPI service runs in Docker and serves whichever model carries the `champion` alias in MLflow.
- GitHub Actions runs the tests on every push. For now there is a single test, on the model's output shape.

Next: authentication on the API, a BentoML version of the service, Airflow, Nginx with a small Streamlit page, then monitoring. The full plan and the reasons behind it are in [ARCHITECTURE.md](ARCHITECTURE.md).

## Run it

You need Docker, [uv](https://docs.astral.sh/uv/) and about 10 GB of free disk space. No account or token is required.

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

Both point to MLflow. The first is used by the API inside Docker, the second when you run the API directly on your machine.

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

Then open http://localhost:8080, go to **Models > covid-resnet50**, and add the alias `champion` to version 1. The API won't start without it.

**4. Start everything**

```bash
docker compose up -d --build
```

The first build takes a few minutes, mostly to install PyTorch. The image takes about 2 GB on disk.

## Try it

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

Watch out for one thing: an image and its mask have the same file name. If you send the wrong mask, the API doesn't complain, it just gives a wrong answer. I once got 0.07 instead of 0.98 for this patient because of a one-digit typo.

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
uv run uvicorn covid_mlops.api:app --reload          # API without Docker (stop the covid-api container first)
uv run dvc repro                                     # rerun the pipeline stages that changed
```

On a fresh clone, `dvc repro` trains a model, because the one produced by my last run isn't published. Training settings are in `params.yaml`. The pipeline registers each new model in MLflow, but it never moves the `champion` alias. That stays a manual decision.

If you need to redo the split, note that it reads the image list from PostgreSQL. The table has to be created by hand before running `scripts/full_db.py`.

## Known limits

- The model needs a lung mask, and a new X-ray doesn't come with one. A U-Net should produce it later.
- The API has no authentication and no HTTPS yet, so don't expose it to the Internet.

## Data

The images come from the [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database), created by researchers from Qatar University and the University of Dhaka with their collaborators. Its authors ask that these papers be cited:

- M.E.H. Chowdhury et al., "Can AI help in screening Viral and COVID-19 pneumonia?", IEEE Access, vol. 8, 2020, pp. 132665-132676.
- T. Rahman et al., "Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images", arXiv:2012.02238, 2020.
