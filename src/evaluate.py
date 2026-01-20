import joblib
import pandas as pd
from sklearn.metrics import f1_score

DATA_PATH = "customer_churn_large_dataset.xlsx"

def evaluate_model(model_path: str):
    df = pd.read_excel(DATA_PATH)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    model = joblib.load(model_path)
    preds = model.predict(X)

    f1 = f1_score(y, preds)
    return f1
