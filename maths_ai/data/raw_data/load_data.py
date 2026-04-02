import json
import csv
import os
from glob import glob
import pandas as pd
def load_data_tocsv(file_):
    df = pd.read_parquet(file_, engine="pyarrow")
 
   # Convert to JSON
    json_str = df.to_json(orient="records", lines=False)
    with open(f"{file_.split(".")[0]}.json", "w") as f:
        f.write(json_str)



if __name__ == "__main__":
    file_ = "train.json"
    load_data_tocsv(file_)