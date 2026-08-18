# AI-Powered Emotion Detection from Text

## Project Overview
This project analyzes text input to detect six emotion categories: Joy, Sadness, Anger, Fear, Surprise, and Neutral. It uses a Machine Learning pipeline with TF-IDF vectorization and a Naive Bayes classifier.

Remember it just a tool which is trained on the intents do not blindly trust!!

## Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download NLTK data (automatically handled in scripts).

## Usage
1. **Train the Model:**
   ```bash
   python src/train.py
   ```
2. **Make Predictions:**
   ```bash
   python src/predict.py
   ```

## Project Structure
- `data/`: Contains the dataset.
- `src/`: Source code for preprocessing, training, and prediction.
