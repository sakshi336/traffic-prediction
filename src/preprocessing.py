import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_data(path):
    df = pd.read_csv(path)
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    return df

def preprocess_data(df):
    # Feature Engineering
    df['Hour'] = df['DateTime'].dt.hour
    df['DayOfWeek'] = df['DateTime'].dt.dayofweek
    df['Month'] = df['DateTime'].dt.month
    df['Year'] = df['DateTime'].dt.year
    df['Day'] = df['DateTime'].dt.day
    
    # Lag features (Important for time series!)
    # We need to sort by Junction and DateTime first
    df = df.sort_values(['Junction', 'DateTime'])
    
    # Create lag features for previous hours (e.g., 1 hour ago, 24 hours ago)
    # Note: In a real streaming scenario, we'd need to fetch these from a database.
    # For training, we shift the dataset.
    for lag in [1, 2, 24]:
        df[f'Vehicles_Lag_{lag}'] = df.groupby('Junction')['Vehicles'].shift(lag)
        
    # Drop rows with NaN values created by lag (initial rows)
    df = df.dropna()
    
    return df

def get_feature_pipeline():
    # Define features
    numeric_features = ['Temperature', 'Hour', 'DayOfWeek', 'Month', 'Vehicles_Lag_1', 'Vehicles_Lag_2', 'Vehicles_Lag_24']
    categorical_features = ['Junction', 'Weather', 'IsHoliday'] # Treat Junction as categorical
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
        
    return preprocessor
