"""Command-line predictor for the trained weather model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

import joblib
import pandas as pd


BASE_DIR: Final[Path] = Path(__file__).resolve().parent
MODEL_PATH: Final[Path] = BASE_DIR / "model.pkl"
DEFAULT_TEMPERATURE: Final[float] = 29.0
DEFAULT_HUMIDITY: Final[float] = 72.0
DEFAULT_WIND_SPEED: Final[float] = 18.0


def load_model_bundle(model_path: Path) -> dict:
    """Load the saved model bundle from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            "model.pkl was not found. Run 'python train_model.py' before predicting."
        )

    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError("model.pkl has an invalid format. Please retrain the model.")

    return bundle


def predict_weather(
    temperature: float,
    humidity: float,
    wind_speed: float,
    model_bundle: dict,
) -> tuple[str, float]:
    """Predict weather and return the predicted label with confidence."""
    model = model_bundle["model"]
    feature_columns = model_bundle["features"]

    sample = pd.DataFrame(
        [[temperature, humidity, wind_speed]],
        columns=feature_columns,
    )

    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]
    confidence = max(probabilities) * 100

    return prediction, confidence


def parse_arguments() -> argparse.Namespace:
    """Read optional command-line inputs, with friendly defaults for testing."""
    parser = argparse.ArgumentParser(description="Predict Sunny, Rainy, or Cloudy weather.")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--humidity", type=float, default=DEFAULT_HUMIDITY)
    parser.add_argument("--wind-speed", type=float, default=DEFAULT_WIND_SPEED)
    return parser.parse_args()


def main() -> None:
    """Run a sample prediction from command-line values."""
    try:
        args = parse_arguments()
        model_bundle = load_model_bundle(MODEL_PATH)
        prediction, confidence = predict_weather(
            args.temperature,
            args.humidity,
            args.wind_speed,
            model_bundle,
        )

        print("\nWeather Prediction")
        print("------------------")
        print(f"Temperature : {args.temperature:.1f} C")
        print(f"Humidity    : {args.humidity:.1f}%")
        print(f"Wind Speed  : {args.wind_speed:.1f} km/h")
        print(f"Prediction  : {prediction}")
        print(f"Confidence  : {confidence:.2f}%")

    except (FileNotFoundError, ValueError) as error:
        print(f"Prediction error: {error}")
    except Exception as error:
        print(f"Unexpected prediction error: {error}")


if __name__ == "__main__":
    main()
