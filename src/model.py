import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
from src.preprocessing import load_data, preprocess_data, get_feature_pipeline

MODEL_PATH = 'models/traffic_model.joblib'

def train_model(data_path='data/traffic_data.csv'):
    print("Loading and preprocessing data...")
    df = load_data(data_path)
    df = preprocess_data(df)
    
    # Define features and target
    # Note: We need to make sure we don't use 'Vehicles' (target) as input, only Lags.
    feature_cols = ['Temperature', 'Hour', 'DayOfWeek', 'Month', 'Vehicles_Lag_1', 'Vehicles_Lag_2', 'Vehicles_Lag_24', 'Junction', 'Weather', 'IsHoliday']
    target_col = 'Vehicles'
    
    X = df[feature_cols]
    y = df[target_col]
    
    # Split data
    # Time-series split is better, but for simplicity we'll use random split 
    # (or better: split by date to avoid leakage)
    split_date = df['DateTime'].max() - pd.Timedelta(days=30)
    
    X_train = df[df['DateTime'] < split_date][feature_cols]
    y_train = df[df['DateTime'] < split_date][target_col]
    X_test = df[df['DateTime'] >= split_date][feature_cols]
    y_test = df[df['DateTime'] >= split_date][target_col]
    
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Build pipeline
    preprocessor = get_feature_pipeline()
    
    # Random Forest is a strong baseline
    model = Pipeline(steps=[('preprocessor', preprocessor),
                            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))])
    
    print("Training model...")
    model.fit(X_train, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2 Score: {r2:.2f}")
    
    # Save model
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    with open('model_training.log', 'w') as f:
        f.write(f"Model saved to {MODEL_PATH}\nMAE: {mae}\nRMSE: {rmse}\nR2: {r2}")
    
    return model, {'mae': mae, 'rmse': rmse, 'r2': r2}

def predict_traffic(current_data_dict):
    """
    Predicts traffic for a single instance or batch.
    current_data_dict: dict containing features required.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Please train the model first.")
        
    model = joblib.load(MODEL_PATH)
    
    # Convert dict to DataFrame
    df = pd.DataFrame([current_data_dict])
    
    # Prediction
    prediction = model.predict(df)
    return prediction[0]

if __name__ == "__main__":
    train_model()
