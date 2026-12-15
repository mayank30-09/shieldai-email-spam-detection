# ShieldAI Email Spam Detection

ShieldAI provides an email classification pipeline with text preprocessing, feature extraction, model training and prediction interfaces.

## Implemented components

- Text cleaning and manual feature extraction.
- Training and prediction code using CatBoost and scikit-learn dependencies.
- A command-line interface and Streamlit application.
- Tests for preprocessing and prediction components.

## Structure

~~~text
src/        Preprocessing, training and prediction
app/        Streamlit interface
tests/      Component tests
main.py     Command-line entry point
~~~

## Setup

~~~sh
python -m venv .venv
python -m pip install -r requirements.txt
~~~

Use the virtual environment's Python interpreter for the following commands.

~~~sh
python main.py --ui
python main.py --help
python -m pytest tests
~~~

## Data and model requirements

Email datasets and serialized models are excluded from this repository. Supply an authorized dataset and train the model using the paths configured in the project before prediction. Review data licensing and privacy requirements first.

## Status and limitations

Training and inference depend on local data and model artifacts. Accuracy and live inference were not verified during migration. The original guide is retained in [PROJECT_GUIDE.md](PROJECT_GUIDE.md).
