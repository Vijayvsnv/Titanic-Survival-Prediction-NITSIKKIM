import json
from train import train_model
from evaluate import evaluate_model

REGISTRY_PATH = "model_registry/production.json"

model, X_test, y_test = train_model()
new_metric = evaluate_model(model, X_test, y_test)

with open(REGISTRY_PATH) as f:
    registry = json.load(f)

print("Production Accuracy:", registry["metric"])
print("New Model Accuracy:", new_metric)

if new_metric >= registry["metric"]:
    print("New model approved for deployment")

    registry["metric"] = round(new_metric, 2)
    registry["version"] = f"v{int(registry['version'][1:]) + 1}"

    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=4)

else:
    print("Model rejected (below production baseline)")
