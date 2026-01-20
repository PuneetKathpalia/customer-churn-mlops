from src.train import train_model
from src.evaluate import evaluate_model
from src.registry import load_registry, update_registry

NEW_VERSION = "v2"

print("🚀 Training new model...")
model_path, new_f1 = train_model(NEW_VERSION)

print(f"📊 New Model F1-score: {new_f1}")

registry = load_registry()
baseline_f1 = registry["production_model"]["f1_score"]

print(f"📉 Baseline Model F1-score: {baseline_f1}")

if new_f1 >= baseline_f1:
    update_registry(NEW_VERSION, new_f1, model_path)
    print("✅ New model promoted to production")
else:
    print("❌ New model rejected (below baseline)")
