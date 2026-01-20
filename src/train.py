import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

DATA_PATH = "customer_churn_large_dataset.xlsx"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

def train_model(version: str):
    print("📥 Loading dataset...")
    df = pd.read_excel(DATA_PATH)

    # Drop ID column if present
    if "CustomerID" in df.columns:
        df = df.drop(columns=["CustomerID"])

    # Keep ONLY numeric columns
    df = df.select_dtypes(include=["int64", "float64"])

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    print(f"📊 Using numeric features only: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=500))
        ]
    )

    print("⏳ Training model...")
    pipeline.fit(X_train, y_train)
    print("✅ Training complete")

    preds = pipeline.predict(X_test)
    f1 = f1_score(y_test, preds)

    model_path = f"{MODEL_DIR}/model_{version}.pkl"
    joblib.dump(pipeline, model_path)

    return model_path, f1
