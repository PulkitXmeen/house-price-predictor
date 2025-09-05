# House Price Predictor

A simple linear regression model to predict house prices based on size and number of bedrooms.

## Features
- Predicts house prices using square footage and bedrooms
- Visualizes data and model performance
- Evaluates model accuracy with R² score and MSE

## Requirements
```
numpy
pandas
matplotlib
scikit-learn
```

## Usage
```bash
python house_price_predictor.py
```

## Results
The model achieves an R² score of approximately 0.85, meaning it explains 85% of the variance in house prices.

## Dataset
Synthetic dataset with 1000 house records including:
- Square footage (500-3000 sq ft)
- Number of bedrooms (1-5)
- Price (target variable)
