import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("House_price.csv")

X = df[
    [
        "Size_sqft",
        "Bedrooms",
        "Bathrooms",
        "Age_years",
        "Distance_city_km",
        "Floor"
    ]
]

y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

joblib.dump(model, "house_price_model.joblib")

print("Model saved successfully")