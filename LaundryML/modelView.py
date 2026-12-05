import joblib
from pathlib import Path
from sklearn.tree import export_text

modelPath = Path(__file__).resolve().parent / "models" / "laundryModel.joblib"

model = joblib.load(modelPath)

print(export_text(
    model,
    feature_names=list(model.feature_names_in_),
    decimals=4
))