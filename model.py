# Market Sales Prediction Using Machine Learning
# Save and Load Model using Joblib (Single Program)

# 1. Import Libraries
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import joblib

# 2. Load Dataset
data = pd.read_csv("/content/market_sales_dataset_1000.csv")

# 3. Separate Features and Target
X = data.drop("Sales", axis=1)
y = data["Sales"]

# 4. Create and Train the Model
model = LinearRegression()
model.fit(X, y)

# 5. Predict Using the Trained Model
y_pred = model.predict(X)

# 6. Calculate Accuracy (R² Score)
accuracy = r2_score(y, y_pred)
print("Model Accuracy (R² Score):", accuracy)
print("Accuracy Percentage:", accuracy * 100, "%")

# 7. Save the Trained Model
joblib.dump(model, "market_sales_model.pkl")
print("\nModel saved successfully as market_sales_model.pkl")

# 8. Load the Saved Model
loaded_model = joblib.load("market_sales_model.pkl")
print("Model loaded successfully")

# 9. Predict Sales using Loaded Model
new_data = pd.DataFrame({
    "Advertising_Budget": [30000],
    "Discount_Percentage": [25],
    "Customer_Footfall": [400],
    "Competitor_Price": [550]
})

new_prediction = loaded_model.predict(new_data)
print("\nPredicted Sales using loaded model:", int(new_prediction[0]))
