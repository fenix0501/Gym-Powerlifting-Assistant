# Gym Powerlifting Assistant

This project is an AI-powered gym assistant that predicts powerlifting performance based on user characteristics. It uses machine learning models to recommend appropriate weights for squats, bench press, and deadlifts.

## Overview

The Gym Powerlifting Assistant combines neural networks (PyTorch) and traditional machine learning models (scikit-learn) to predict optimal lifting weights based on user data including age, body weight, gender, and fitness level. The system includes a Telegram bot interface for easy interaction.

## Features

- **Machine Learning Models**: Uses both PyTorch neural networks and scikit-learn regression models
- **Telegram Bot Interface**: Interactive chatbot for collecting user data and providing recommendations
- **Personalized Recommendations**: Adjusts predictions based on user's fitness level (Beginner, Intermediate, Advanced)
- **Powerlifting Focus**: Specialized for the three main powerlifting movements: squat, bench press, and deadlift

## Components

### Data Processing
- Uses OpenPowerlifting dataset for training
- Filters raw equipment lifts only
- Handles missing values and creates derived features

### Machine Learning Models
- Neural Network models (PyTorch) for squat and bench press prediction
- Linear Regression model (scikit-learn) for deadlift prediction
- Feature engineering including age, body weight, and gender

### Telegram Bot
- Interactive questionnaire to collect user information
- Processes user data through trained models
- Provides personalized workout recommendations

## Files

- `Tg_bote.py`: Main Telegram bot implementation
- `torch.ipynb`: PyTorch neural network training notebooks
- `baseline.ipynb`: Traditional ML model training
- `neural_network_*.pth`: Trained PyTorch models
- `linear_regression_*.joblib`: Trained scikit-learn models
- `openpowerlifting-2024-01-06-4c732975.csv`: Training dataset

## Usage

1. Install dependencies listed in `requirements.txt`
2. Set your Telegram bot token in `Tg_bote.py`
3. Run `python Tg_bote.py` to start the bot
4. Interact with the bot to receive personalized lifting recommendations

## Model Architecture

The neural network consists of:
- Input layer accepting 4 features (Age, Bodyweight, Gender)
- Two hidden layers (64 and 32 neurons)
- ReLU activation functions
- Output layer predicting lifting capacity

## Performance

Models achieve RMSE scores around 30-32 kg on test datasets, indicating reasonable predictive accuracy for powerlifting performance estimation.

## Note

This is a proof-of-concept project for educational purposes. Actual training programs should be designed by qualified professionals and adjusted based on individual response.