import random
import math

class SimpleLinearRegression:
    def __init__(self):
        self.slope = 0
        self.intercept = 0
    
    def fit(self, X, y):
        """Fit linear regression using least squares"""
        n = len(X)
        sum_x = sum(X)
        sum_y = sum(y)
        sum_xy = sum(x * y for x, y in zip(X, y))
        sum_x2 = sum(x * x for x in X)
        
        # Calculate slope and intercept
        self.slope = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
        self.intercept = (sum_y - self.slope * sum_x) / n
    
    def predict(self, X):
        """Make predictions"""
        return [self.slope * x + self.intercept for x in X]
    
    def score(self, X, y):
        """Calculate R-squared score"""
        y_pred = self.predict(X)
        y_mean = sum(y) / len(y)
        
        ss_tot = sum((yi - y_mean) ** 2 for yi in y)
        ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y, y_pred))
        
        return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

def generate_house_data(n=200):
    """Generate synthetic house price data"""
    random.seed(42)
    houses = []
    
    for _ in range(n):
        sqft = random.uniform(800, 2500)
        # Price = $120 per sqft + noise
        price = sqft * 120 + random.uniform(-15000, 15000)
        price = max(price, 50000)  # Minimum price
        houses.append((sqft, price))
    
    return houses

def train_test_split(data, test_size=0.2):
    """Split data into training and testing sets"""
    random.shuffle(data)
    split_idx = int(len(data) * (1 - test_size))
    return data[:split_idx], data[split_idx:]

def calculate_mse(actual, predicted):
    """Calculate Mean Squared Error"""
    return sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual)

def main():
    print("Simple House Price Predictor")
    print("=" * 40)
    
    # Generate data
    houses = generate_house_data(200)
    print(f"Generated {len(houses)} house records")
    
    # Split data
    train_data, test_data = train_test_split(houses)
    
    # Prepare training data
    X_train = [house[0] for house in train_data]
    y_train = [house[1] for house in train_data]
    
    # Prepare test data
    X_test = [house[0] for house in test_data]
    y_test = [house[1] for house in test_data]
    
    # Train model
    model = SimpleLinearRegression()
    model.fit(X_train, y_train)
    
    print(f"\nModel trained on {len(train_data)} houses")
    print(f"Slope: ${model.slope:.2f} per sq ft")
    print(f"Intercept: ${model.intercept:,.0f}")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate model
    r2 = model.score(X_test, y_test)
    mse = calculate_mse(y_test, y_pred)
    rmse = math.sqrt(mse)
    
    print(f"\nModel Performance:")
    print(f"R² Score: {r2:.3f}")
    print(f"RMSE: ${rmse:,.0f}")
    
    # Show some predictions
    print(f"\nSample Predictions:")
    for i in range(min(5, len(X_test))):
        actual = y_test[i]
        predicted = y_pred[i]
        sqft = X_test[i]
        error = abs(actual - predicted)
        print(f"{sqft:.0f} sq ft: Actual ${actual:,.0f}, Predicted ${predicted:,.0f}, Error ${error:,.0f}")
    
    # Interactive prediction
    print(f"\nTry your own predictions:")
    test_sizes = [1000, 1500, 2000, 2500]
    for size in test_sizes:
        price = model.slope * size + model.intercept
        print(f"{size} sq ft house: ${price:,.0f}")

if __name__ == "__main__":
    main()
