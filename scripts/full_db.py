from pathlib import Path
import hashlib
from dotenv import load_dotenv 
import os 
import psycopg
load_dotenv()     

POSTGRES_USER = os.environ["POSTGRES_USER"]       
POSTGRES_PASSWORD = os.environ["POSTGRES_PASSWORD"]
POSTGRES_DB = os.environ["POSTGRES_DB"]



path_to_raw = Path("data/raw")

labels = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]

all_entries=[]
for label in labels:
    path_to_label = path_to_raw / label
    path_to_images = path_to_label / "images"
    path_to_masks = path_to_label / "masks"
    for image in path_to_images.glob("*.png"):
        mask = path_to_masks / image.name
        # ici : le hash, puis le tuple
        hash_md5 = hashlib.md5(image.read_bytes()).hexdigest()
        entry = (str(image), str(mask), label, hash_md5)
        all_entries.append(entry)


requete = """
INSERT INTO image_table (image_path, mask_path, label, md5)
VALUES (%s, %s, %s, %s)
ON CONFLICT DO NOTHING
"""

with psycopg.connect(host="localhost", port=5432, user=POSTGRES_USER, password=POSTGRES_PASSWORD, dbname=POSTGRES_DB) as conn:
    with conn.cursor() as cur:
        cur.executemany(requete, all_entries)