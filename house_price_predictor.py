import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def generate_data():
    """Generate synthetic house price data"""
    np.random.seed(42)
    n_samples = 1000
    
    # Features
    sqft = np.random.uniform(500, 3000, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    
    # Price calculation with some noise
    price = (sqft * 150) + (bedrooms * 10000) + np.random.normal(0, 20000, n_samples)
    price = np.maximum(price, 50000)  # Minimum price
    
    return pd.DataFrame({
        'sqft': sqft,
        'bedrooms': bedrooms,
        'price': price
    })

def train_model(df):
    """Train linear regression model"""
    X = df[['sqft', 'bedrooms']]
    y = df['price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    return model, X_test, y_test, y_pred

def evaluate_model(y_test, y_pred):
    """Evaluate model performance"""
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Performance:")
    print(f"R² Score: {r2:.3f}")
    print(f"MSE: ${mse:,.0f}")
    print(f"RMSE: ${np.sqrt(mse):,.0f}")
    
    return r2, mse

def plot_results(y_test, y_pred):
    """Plot actual vs predicted prices"""
    plt.figure(figsize=(10, 6))
    
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price ($)')
    plt.ylabel('Predicted Price ($)')
    plt.title('Actual vs Predicted Prices')
    
    plt.subplot(1, 2, 2)
    residuals = y_test - y_pred
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Price ($)')
    plt.ylabel('Residuals ($)')
    plt.title('Residual Plot')
    
    plt.tight_layout()
    plt.savefig('model_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def predict_price(model, sqft, bedrooms):
    """Predict price for new house"""
    prediction = model.predict([[sqft, bedrooms]])
    return prediction[0]

def main():
    print("House Price Predictor using Linear Regression\n")
    
    # Generate and display data
    df = generate_data()
    print(f"Dataset created with {len(df)} houses")
    print(f"Average price: ${df['price'].mean():,.0f}")
    print(f"Price range: ${df['price'].min():,.0f} - ${df['price'].max():,.0f}\n")
    
    # Train model
    model, X_test, y_test, y_pred = train_model(df)
    
    # Show coefficients
    print(f"Model Coefficients:")
    print(f"Square footage coefficient: ${model.coef_[0]:.2f} per sq ft")
    print(f"Bedroom coefficient: ${model.coef_[1]:,.0f} per bedroom")
    print(f"Intercept: ${model.intercept_:,.0f}\n")
    
    # Evaluate
    evaluate_model(y_test, y_pred)
    
    # Plot results
    plot_results(y_test, y_pred)
    
    # Example predictions
    print(f"\nExample Predictions:")
    print(f"1500 sq ft, 3 bedrooms: ${predict_price(model, 1500, 3):,.0f}")
    print(f"2500 sq ft, 4 bedrooms: ${predict_price(model, 2500, 4):,.0f}")
    print(f"1000 sq ft, 2 bedrooms: ${predict_price(model, 1000, 2):,.0f}")

if __name__ == "__main__":
    main()
