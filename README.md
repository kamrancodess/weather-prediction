# Weather Prediction ML App

A complete beginner-friendly machine learning project that predicts whether the weather is **Sunny**, **Rainy**, or **Cloudy** from three simple inputs:

- Temperature
- Humidity
- Wind speed

The project uses a real trained `RandomForestClassifier` model and includes both a command-line predictor and a modern Streamlit web interface.

## Project Journey

This project is special to me because it is my **first machine learning model**, built soon after completing my Machine Learning course. I wanted to create something practical instead of only keeping theory in notebooks, so I chose a weather prediction idea that uses simple real-world inputs and turns them into a complete working application.

I built this project step by step over around **2 weeks**. The goal was not only to train a model, but also to understand the full workflow of a machine learning project from dataset creation to deployment-style UI.

The process included:

- Creating a realistic weather dataset with temperature, humidity, wind speed, and weather labels
- Understanding how different weather patterns affect predictions
- Training a Random Forest model using Scikit-learn
- Testing predictions from the command line
- Saving the trained model with Joblib
- Building a clean Streamlit web app for users
- Writing documentation so anyone can run the project easily

## Challenges I Faced

While building this project, I learned that a machine learning project is not only about training a model. Some of the main challenges were:

- Designing a dataset that followed realistic weather patterns
- Making sure the model was trained on the correct feature columns
- Saving and loading the model properly using `model.pkl`
- Showing prediction confidence in a clear way
- Creating a Streamlit UI that looks modern and professional
- Keeping the project organized enough to be used as a portfolio project

Completing this project helped me understand how machine learning connects with real applications. It gave me confidence to build more advanced ML projects in the future.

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
|
|-- dataset.csv
|-- train_model.py
|-- predictor.py
|-- app.py
|-- model.pkl
|-- requirements.txt
|-- README.md
|
|-- screenshots/
|
`-- assets/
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

If the `streamlit` command is not recognized, run:

```bash
python -m streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Screenshots

### Home Screen

![Weather Prediction App Home Screen](screenshots/home-screen.png)

### Sunny Prediction

![Sunny Weather Prediction](screenshots/sunny-prediction.png)

### Cloudy Prediction

![Cloudy Weather Prediction](screenshots/cloudy-prediction.png)

### Rainy Prediction

![Rainy Weather Prediction](screenshots/rainy-prediction.png)

## How It Works

The model learns weather patterns from the dataset:

- High humidity with stronger wind usually indicates **Rainy**
- High temperature with lower humidity usually indicates **Sunny**
- Moderate conditions usually indicate **Cloudy**

The Streamlit app loads the saved `model.pkl`, collects input values from sliders, predicts the weather class, and displays the confidence score dynamically.

## Portfolio Notes

This project is designed to be simple enough for beginners while still looking like a real machine learning application. It includes a clean folder structure, reproducible training script, saved model, user-facing interface, and clear documentation.
