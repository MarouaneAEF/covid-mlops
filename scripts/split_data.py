

from dotenv import load_dotenv 
import psycopg
import os 
import pandas as pd 
from sklearn.model_selection import train_test_split

load_dotenv()     


POSTGRES_USER = os.environ["POSTGRES_USER"]       
POSTGRES_PASSWORD = os.environ["POSTGRES_PASSWORD"]
POSTGRES_DB = os.environ["POSTGRES_DB"]


request = "SELECT image_path, mask_path, label, md5 FROM image_table ORDER BY image_path"
with psycopg.connect(host="localhost", port=5432, user=POSTGRES_USER, password=POSTGRES_PASSWORD, dbname=POSTGRES_DB) as conn:
    with conn.cursor() as cur:
        cur.execute(request)
        df = pd.DataFrame(cur.fetchall(), columns=["image_path", "mask_path", "label", "md5"])

unique = df.drop_duplicates("md5")
train, reste = train_test_split(unique, 
                                train_size=.7, 
                                random_state=42, 
                                stratify=unique["label"]
                                )


os.makedirs("data/splits", exist_ok=True)

test, val = train_test_split(reste, 
                             train_size=.5,
                             random_state=42,
                             stratify=reste["label"]
                             )
# train_complet = df[df["md5"].isin(train["md5"])]
#print(len(df), len(unique), len(train), len(test), len(val))

train.to_csv("data/splits/train.csv", index=False)
test.to_csv("data/splits/test.csv", index=False)
val.to_csv("data/splits/val.csv", index=False)