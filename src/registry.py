import json
import os
import shutil

REGISTRY_PATH = "model_registry/registry.json"
PROD_MODEL_PATH = "models/production_model.pkl"

os.makedirs("model_registry", exist_ok=True)

def load_registry():
    if not os.path.exists(REGISTRY_PATH):
        registry = {
            "production_model": {
                "version": "v1",
                "f1_score": 0.0,
                "model_path": PROD_MODEL_PATH
            }
        }
        with open(REGISTRY_PATH, "w") as f:
            json.dump(registry, f, indent=4)
        return registry

    with open(REGISTRY_PATH, "r") as f:
        return json.load(f)

def update_registry(new_version, new_f1, model_path):
    registry = load_registry()

    shutil.copy(model_path, PROD_MODEL_PATH)

    registry["production_model"] = {
        "version": new_version,
        "f1_score": new_f1,
        "model_path": PROD_MODEL_PATH
    }

    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=4)
