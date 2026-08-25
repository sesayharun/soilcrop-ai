import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "Crop_recommendation.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def train():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Place Crop_recommendation.csv inside the data folder before training."
        )

    data = pd.read_csv(DATASET_PATH)
    required = set(FEATURES + ["label"])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    X = data[FEATURES]
    y = data["label"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="weighted", zero_division=0
    )

    feature_ranges = {
        feature: {"min": float(data[feature].min()), "max": float(data[feature].max())}
        for feature in FEATURES
    }
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "dataset_rows": len(data),
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "class_count": int(y.nunique()),
        "classes": sorted(y.unique().tolist()),
        "feature_ranges": feature_ranges,
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACT_DIR / "crop_model.joblib")
    (ARTIFACT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {"feature": FEATURES, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False).to_csv(
        ARTIFACT_DIR / "feature_importance.csv", index=False
    )
    print(f"Model trained on {len(X_train)} rows and tested on {len(X_test)} rows.")
    print(f"Accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    train()

