"""Streamlit web app for the Machine Learning Weather Prediction project."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import joblib
import pandas as pd
import streamlit as st


BASE_DIR: Final[Path] = Path(__file__).resolve().parent
MODEL_PATH: Final[Path] = BASE_DIR / "model.pkl"

WEATHER_STYLES: Final[dict[str, dict[str, str]]] = {
    "Sunny": {
        "emoji": "☀️",
        "message": "Bright, dry, and comfortable conditions are likely.",
        "accent": "#f59e0b",
    },
    "Rainy": {
        "emoji": "🌧️",
        "message": "Humid and windy inputs point toward rainfall.",
        "accent": "#2563eb",
    },
    "Cloudy": {
        "emoji": "☁️",
        "message": "Moderate conditions suggest a cloudy sky.",
        "accent": "#64748b",
    },
}


@st.cache_resource
def load_model_bundle() -> dict:
    """Load the trained model once and reuse it while the app is running."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.pkl is missing. Please run python train_model.py first.")

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError("model.pkl has an invalid format. Please retrain the model.")

    return bundle


def predict_weather(
    temperature: float,
    humidity: float,
    wind_speed: float,
    model_bundle: dict,
) -> tuple[str, float]:
    """Predict weather using the trained ML model."""
    model = model_bundle["model"]
    feature_columns = model_bundle["features"]
    sample = pd.DataFrame([[temperature, humidity, wind_speed]], columns=feature_columns)

    prediction = model.predict(sample)[0]
    confidence = max(model.predict_proba(sample)[0]) * 100

    return prediction, confidence


def apply_custom_styles() -> None:
    """Add a polished weather-themed UI on top of Streamlit components."""
    st.markdown(
        """
        <style>
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(255, 255, 255, 0.78), transparent 28%),
                    linear-gradient(135deg, #7dd3fc 0%, #bae6fd 34%, #fef3c7 68%, #fde68a 100%);
                color: #102033;
            }

            [data-testid="stHeader"] {
                background: transparent;
            }

            [data-testid="stSidebar"] {
                background: rgba(255, 255, 255, 0.74);
                border-right: 1px solid rgba(255, 255, 255, 0.48);
            }

            .main .block-container {
                max-width: 980px;
                padding-top: 3rem;
                padding-bottom: 3rem;
            }

            .hero {
                text-align: center;
                padding: 2.2rem 2rem 1.4rem;
            }

            .hero h1 {
                font-size: 2.7rem;
                line-height: 1.1;
                margin-bottom: 0.7rem;
                color: #0f172a;
            }

            .hero p {
                max-width: 680px;
                margin: 0 auto;
                color: #334155;
                font-size: 1.06rem;
            }

            .glass-card {
                background: rgba(255, 255, 255, 0.72);
                border: 1px solid rgba(255, 255, 255, 0.7);
                box-shadow: 0 20px 55px rgba(15, 23, 42, 0.13);
                backdrop-filter: blur(18px);
                border-radius: 24px;
                padding: 1.5rem;
                margin: 1rem 0;
            }

            .prediction-card {
                text-align: center;
                padding: 1.7rem 1.5rem;
            }

            .weather-emoji {
                font-size: 4rem;
                line-height: 1;
                margin-bottom: 0.35rem;
            }

            .prediction-label {
                font-size: 2rem;
                font-weight: 800;
                color: #0f172a;
                margin-bottom: 0.25rem;
            }

            .prediction-copy {
                color: #475569;
                margin-top: 0.4rem;
            }

            .stButton > button {
                width: 100%;
                border-radius: 999px;
                border: 0;
                padding: 0.8rem 1.2rem;
                background: linear-gradient(135deg, #0ea5e9, #0284c7);
                color: white;
                font-weight: 700;
                box-shadow: 0 12px 28px rgba(2, 132, 199, 0.28);
            }

            .stSlider [data-baseweb="slider"] {
                padding-top: 0.6rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(model_accuracy: float) -> None:
    """Render project details in the sidebar."""
    with st.sidebar:
        st.title("🌦️ Project Guide")
        st.info(
            "This app predicts a weather category from temperature, humidity, "
            "and wind speed using a trained machine learning model."
        )

        st.subheader("Technologies")
        st.write("Python")
        st.write("Pandas")
        st.write("Scikit-learn")
        st.write("Joblib")
        st.write("Streamlit")

        st.subheader("ML Algorithm")
        st.write("RandomForestClassifier")

        st.metric("Saved Model Accuracy", f"{model_accuracy * 100:.2f}%")


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title="Weather Prediction ML App",
        page_icon="🌦️",
        layout="centered",
    )
    apply_custom_styles()

    try:
        model_bundle = load_model_bundle()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    model_accuracy = float(model_bundle.get("accuracy", 0.0))
    render_sidebar(model_accuracy)

    st.markdown(
        """
        <div class="hero">
            <h1>🌦️ Weather Prediction ML App</h1>
            <p>
                A beginner-friendly machine learning application that predicts
                Sunny, Rainy, or Cloudy weather from real numerical inputs.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Enter Weather Conditions")

    temperature = st.slider("Temperature (°C)", min_value=0, max_value=45, value=28, step=1)
    humidity = st.slider("Humidity (%)", min_value=0, max_value=100, value=65, step=1)
    wind_speed = st.slider("Wind Speed (km/h)", min_value=0, max_value=45, value=15, step=1)

    col_one, col_two, col_three = st.columns(3)
    col_one.metric("Temperature", f"{temperature} °C")
    col_two.metric("Humidity", f"{humidity}%")
    col_three.metric("Wind Speed", f"{wind_speed} km/h")

    predict_button = st.button("Predict Weather")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="glass-card prediction-card">', unsafe_allow_html=True)

    if predict_button:
        prediction, confidence = predict_weather(
            temperature,
            humidity,
            wind_speed,
            model_bundle,
        )
        style = WEATHER_STYLES.get(prediction, WEATHER_STYLES["Cloudy"])

        st.markdown(
            f"""
            <div class="weather-emoji">{style["emoji"]}</div>
            <div class="prediction-label" style="color: {style["accent"]};">{prediction}</div>
            <div class="prediction-copy">{style["message"]}</div>
            """,
            unsafe_allow_html=True,
        )

        st.metric("Prediction Confidence", f"{confidence:.2f}%")

        if prediction == "Sunny":
            st.success("The model predicts sunny weather for these conditions.")
        elif prediction == "Rainy":
            st.warning("The model predicts rainy weather. Carry an umbrella.")
        else:
            st.info("The model predicts cloudy weather for these conditions.")
    else:
        st.info("Adjust the sliders and click Predict Weather to see the ML result.")

    st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
