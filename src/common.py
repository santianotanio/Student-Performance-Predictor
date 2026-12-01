import pandas as pd

CSV_PATH = "data/student-mat.csv"   # the UCI file uses ';' as separator

def load_data():
    df = pd.read_csv(CSV_PATH, sep=";")
    # Target: pass = final grade G3 >= 10 (out of 20)
    df["passed"] = (df["G3"] >= 10).astype(int)
    return df
