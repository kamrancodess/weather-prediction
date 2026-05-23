"""Train and save the weather prediction machine learning model.

This script loads the local dataset, trains a Random Forest classifier, prints
the model accuracy, and saves a reusable model bundle to model.pkl.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


BASE_DIR: Final[Path] = Path(__file__).resolve().parent
DATASET_PATH: Final[Path] = BASE_DIR / "dataset.csv"
MODEL_PATH: Final[Path] = BASE_DIR / "model.pkl"
FEATURE_COLUMNS: Final[list[str]] = ["temperature", "humidity", "wind_speed"]
TARGET_COLUMN: Final[str] = "weather"


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load the weather dataset and validate that required columns exist."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file was not found: {dataset_path}")

    data = pd.read_csv(dataset_path)
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in data.columns]

    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return data


def train_model(data: pd.DataFrame) -> tuple[RandomForestClassifier, float, str]:
    """Train the Random Forest model and return the model, accuracy, and report."""
    features = data[FEATURE_COLUMNS]
    labels = data[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)

    return model, accuracy, report


def save_model(model: RandomForestClassifier, accuracy: float, model_path: Path) -> None:
    """Save the trained model plus helpful metadata for the app and predictor."""
    model_bundle = {
        "model": model,
        "accuracy": accuracy,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "classes": list(model.classes_),
    }
    joblib.dump(model_bundle, model_path)


def main() -> None:
    """Run the full training workflow with beginner-friendly error messages."""
    try:
        print("Loading dataset...")
        data = load_dataset(DATASET_PATH)

        print("Training Random Forest model...")
        model, accuracy, report = train_model(data)

        print("\nModel Evaluation")
        print("----------------")
        print(f"Accuracy: {accuracy * 100:.2f}%")
        print("\nClassification Report:")
        print(report)

        save_model(model, accuracy, MODEL_PATH)
        print(f"\nModel saved successfully as: {MODEL_PATH.name}")

    except FileNotFoundError as error:
        print(f"File error: {error}")
    except ValueError as error:
        print(f"Data validation error: {error}")
    except Exception as error:  # Keeps beginner users from seeing a raw traceback.
        print(f"Unexpected training error: {error}")


if __name__ == "__main__":
    main()
