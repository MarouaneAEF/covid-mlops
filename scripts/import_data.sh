#!/usr/bin/env bash
# Copy the Kaggle images and masks into data/raw.
set -euo pipefail

SOURCE="$HOME/Documents/04_Projets/Covid/projet_covid/COVID-19_Radiography_Dataset"

mkdir -p data/raw
rsync -a \
  --exclude 'ds2_*' \
  --exclude 'train_COVID19*' \
  --exclude 'test_COVID19*' \
  --exclude '.DS_Store' \
  "$SOURCE/" data/raw/