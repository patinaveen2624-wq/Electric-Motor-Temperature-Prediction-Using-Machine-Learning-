import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

# Load dataset
df = pd.read_csv('../data/data.csv')

print("Columns:", df.columns)

# 🔥 Feature Engineering (NEW)
df['power'] = df['u_d'] * df['i_d'] + df['u_q'] * df['i_q']

# ✅ Select best features
X = df[['ambient','coolant','u_d','u_q','motor_speed','i_d','i_q','power']]
y = df['pm']

# Scaling
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor(n_estimators=50, n_jobs=-1)
model.fit(X_train, y_train)

# Evaluation
pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, pred))

print("✅ RMSE:", rmse)

# Save
os.makedirs('../models', exist_ok=True)
joblib.dump(model, '../models/model.pkl')
joblib.dump(scaler, '../models/scaler.pkl')

print("✅ Model Saved Successfully!")
