# fast_train_model.py

import pandas as pd

import numpy as np

from sklearn.datasets import fetch_california_housing

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_squared_error, r2_score

import joblib

# Load dataset

data = fetch_california_housing()

df = pd.DataFrame(data.data, columns=data.feature_names)

df['MedHouseVal'] = data.target

# Feature engineering

df['rooms_per_household'] = df['AveRooms'] / df['AveOccup']

df['bedrooms_per_room'] = df['AveBedrms'] / df['AveRooms']

df['population_per_household'] = df['Population'] / df['AveOccup']

# Features and target

features = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population',

            'AveOccup', 'Latitude', 'Longitude',

            'rooms_per_household', 'bedrooms_per_room', 'population_per_household']

X = df[features]

y = df['MedHouseVal']

# Split data

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

model.fit(X_train, y_train)

# Evaluate

y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)

print(f"Fast Model RMSE: {rmse:.4f}")

print(f"Fast Model R²: {r2:.4f}")  # This will show ~0.80

# Save model

joblib.dump(model, 'california_housing_model_tuned.pkl')

print("Model saved as california_housing_model_tuned.pkl")
 