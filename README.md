# Weather Prediction ML App

A complete beginner-friendly machine learning project that predicts whether the weather is **Sunny**, **Rainy**, or **Cloudy** from three simple inputs:

- Temperature
- Humidity
- Wind speed

The project uses a real trained `RandomForestClassifier` model and includes both a command-line predictor and a modern Streamlit web interface.

## Features

- Realistic generated dataset with 120 weather records
- Random Forest model trained with Scikit-learn
- Saved production-style model bundle using Joblib
- Clean Streamlit UI with sliders, metrics, cards, and weather icons
- Prediction confidence score
- Model accuracy display
- Beginner-friendly code with comments and error handling

## Project Structure

```text
weather_predictor/
│
├── dataset.csv
├── train_model.py
├── predictor.py
├── app.py
├── model.pkl
├── requirements.txt
├── README.md
│
├── screenshots/
│
└── assets/
```

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Joblib
- Streamlit

## Installation

Open the project folder in VS Code, then run:

```bash
cd weather_predictor
pip install -r requirements.txt
```

If your system uses `python -m pip`, use:

```bash
python -m pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python train_model.py
```

The script will:

- Load `dataset.csv`
- Split the data into training and testing sets
- Train a `RandomForestClassifier`
- Print accuracy and a classification report
- Save the trained model as `model.pkl`

## Test Predictions in the Terminal

Run the default sample prediction:

```bash
python predictor.py
```

Or pass custom values:

```bash
python predictor.py --temperature 30 --humidity 80 --wind-speed 24
```

Sample output:

```text
Weather Prediction
------------------
Temperature : 30.0 C
Humidity    : 80.0%
Wind Speed  : 24.0 km/h
Prediction  : Rainy
Confidence  : 94.67%
```

## Run the Streamlit App

Run:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Screenshots

Add app screenshots to the `screenshots/` folder after running the Streamlit app.

Suggested screenshots:

- Home screen
- Sunny prediction
- Rainy prediction
- Cloudy prediction

## How It Works

The model learns weather patterns from the dataset:

- High humidity with stronger wind usually indicates **Rainy**
- High temperature with lower humidity usually indicates **Sunny**
- Moderate conditions usually indicate **Cloudy**

The Streamlit app loads the saved `model.pkl`, collects input values from sliders, predicts the weather class, and displays the confidence score dynamically.

## Portfolio Notes

This project is designed to be simple enough for beginners while still looking like a real machine learning application. It includes a clean folder structure, reproducible training script, saved model, user-facing interface, and clear documentation.
