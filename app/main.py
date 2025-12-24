import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import sys
import os
from datetime import datetime, timedelta

# Add root to path so we can import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import preprocess_data

# Configuration
st.set_page_config(
    page_title="Traffic Prediction & Optimization System",
    page_icon="🚦",
    layout="wide"
)

# Constants
MODEL_PATH = 'models/traffic_model.joblib'
DATA_PATH = 'data/traffic_data.csv'

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    return df

# Load Model
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

df = load_data()
model = load_model()

# Sidebar
st.sidebar.title("🚦 Traffic System")
page = st.sidebar.radio("Navigation", ["Dashboard", "Prediction & Optimization", "About"])

if page == "Dashboard":
    st.title("📊 Traffic Monitoring Dashboard")
    
    # KPIs
    total_vehicles = df['Vehicles'].sum()
    avg_traffic = df['Vehicles'].mean()
    busiest_junction = df.groupby('Junction')['Vehicles'].mean().idxmax()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Traffic Volume (Year)", f"{total_vehicles:,}")
    col2.metric("Average Traffic Flow", f"{avg_traffic:.1f} vehicles/hr")
    col3.metric("Busiest Junction", f"Junction {busiest_junction}")
    
    # Charts
    st.subheader("Traffic Trends Over Time")
    daily_traffic = df.groupby(df['DateTime'].dt.date)['Vehicles'].sum().reset_index()
    fig_daily = px.line(daily_traffic, x='DateTime', y='Vehicles', title='Daily Traffic Volume')
    st.plotly_chart(fig_daily, use_container_width=True)
    
    st.subheader("Traffic by Junction")
    fig_box = px.box(df, x='Junction', y='Vehicles', color='Junction', title='Traffic Distribution by Junction')
    st.plotly_chart(fig_box, use_container_width=True)
    
    st.subheader("Hourly Traffic Pattern (Average)")
    hourly_traffic = df.groupby('DateTime')['Vehicles'].mean().groupby(df['DateTime'].dt.hour).mean().reset_index()
    fig_hourly = px.bar(hourly_traffic, x='DateTime', y='Vehicles', title='Average Hourly Traffic', labels={'DateTime': 'Hour'})
    st.plotly_chart(fig_hourly, use_container_width=True)

elif page == "Prediction & Optimization":
    st.title("🔮 Prediction & Optimization")
    
    if model is None:
        st.warning("⚠️ Model not found. Training model now... (This happens once on first deploy)")
        with st.spinner("Training model on new data..."):
            from src.model import train_model
            model, metrics = train_model()
        st.success(f"✅ Model trained! R² Score: {metrics['r2']:.2f}")
    
    if model is None:
        # Fallback if training failed
        st.error("Model could not be loaded or trained.")
        st.stop()
        
    st.subheader("Real-time Prediction Interface")
    
    with st.container():
        col1, col2, col3 = st.columns(3)
        
        with col1:
            junction_input = st.selectbox("Select Junction", [1, 2, 3, 4])
            weather_input = st.selectbox("Current Weather", ["Clear", "Cloudy", "Rain", "Snow"])
            
        with col2:
            date_input = st.date_input("Date", datetime.now())
            time_input = st.time_input("Time", datetime.now().time())
            
        with col3:
            temp_input = st.number_input("Temperature (°C)", value=20)
            is_holiday_input = st.checkbox("Is Holiday?")
            
        # Prepare input for prediction
        # We need to reconstruct the features: 
        # 'Temperature', 'Hour', 'DayOfWeek', 'Month', 'Vehicles_Lag_1', 'Vehicles_Lag_2', 'Vehicles_Lag_24', 'Junction', 'Weather', 'IsHoliday'
        
        # Weather mapping
        weather_map = {"Clear": 0, "Cloudy": 1, "Rain": 2, "Snow": 3}
        weather_val = weather_map[weather_input]
        
        # Datetime processing
        dt_input = datetime.combine(date_input, time_input)
        hour = dt_input.hour
        dayofweek = dt_input.weekday()
        month = dt_input.month
        
        # Fetch Lag Features from Historical Data (Simulated)
        # In a real system, we query the DB for the last known values.
        # Here we will try to find the closest past data in our CSV or just simulate reasonable lags if future.
        
        # Find data for this junction around this time in history (to mock lags)
        # or if date is within range, use actuals.
        
        # Simplified Lag Logic:
        # If the user asks for a future date, we assume the "Lags" are similar to the same day/time in previous year or recent history.
        # For this demo, let's take the average traffic for this hour/junction as the "Lag" estimate if actual lag not found.
        
        def get_estimated_lag(junction, target_dt, hours_back):
            # Try to find exact match
            lag_time = target_dt - timedelta(hours=hours_back)
            row = df[(df['Junction'] == junction) & (df['DateTime'] == lag_time)]
            if not row.empty:
                return row['Vehicles'].values[0]
            
            # If not found, use average for that hour/junction
            avg_val = df[(df['Junction'] == junction) & (df['DateTime'].dt.hour == lag_time.hour)]['Vehicles'].mean()
            return avg_val
            
        lag_1 = get_estimated_lag(junction_input, dt_input, 1)
        lag_2 = get_estimated_lag(junction_input, dt_input, 2)
        lag_24 = get_estimated_lag(junction_input, dt_input, 24)
        
        if st.button("Predict Congestion"):
            # Construct DataFrame
            input_data = pd.DataFrame({
                'Temperature': [temp_input],
                'Hour': [hour],
                'DayOfWeek': [dayofweek],
                'Month': [month],
                'Vehicles_Lag_1': [lag_1],
                'Vehicles_Lag_2': [lag_2],
                'Vehicles_Lag_24': [lag_24],
                'Junction': [junction_input],
                'Weather': [weather_val],
                'IsHoliday': [1 if is_holiday_input else 0]
            })
            
            prediction = model.predict(input_data)[0]
            
            st.divider()
            
            # Display Results
            c1, c2, c3 = st.columns(3)
            
            c1.metric("Predicted Traffic Volume", f"{int(prediction)} vehicles")
            
            # Determine Congestion Level
            # Thresholds: Low < 30, Medium 30-70, High > 70 (Adjust based on data)
            congestion_level = "Low"
            color = "green"
            if prediction > 70:
                congestion_level = "High"
                color = "red"
            elif prediction > 30:
                congestion_level = "Medium"
                color = "orange"
                
            c2.markdown(f"### Congestion Level: <span style='color:{color}'>{congestion_level}</span>", unsafe_allow_html=True)
            
            # Optimization Suggestion
            st.subheader("💡 Traffic Optimization Strategy")
            if congestion_level == "High":
                st.warning("⚠️ High Congestion Detected!")
                st.markdown("""
                **Recommended Actions:**
                - **Traffic Light Control:** Increase Green Light duration by **20%** for this junction.
                - **Diversion:** Suggest alternative route via **Route B**.
                - **Alert:** Send notification to traffic control center.
                """)
            elif congestion_level == "Medium":
                st.info("ℹ️ Moderate Traffic.")
                st.markdown("""
                **Recommended Actions:**
                - **Traffic Light Control:** Standard timing or slight increase (+10%) in Green Light.
                - **Monitoring:** Continue monitoring for spikes.
                """)
            else:
                st.success("✅ Smooth Traffic Flow.")
                st.markdown("""
                **Recommended Actions:**
                - **Traffic Light Control:** Optimize for fuel efficiency (reduce idle time).
                - **Maintenance:** Good time for road maintenance if scheduled.
                """)
                
            # Visualization of Prediction vs Lags
            st.write("Context Data:")
            chart_data = pd.DataFrame({
                'Time': ['24h Ago', '2h Ago', '1h Ago', 'Prediction'],
                'Volume': [lag_24, lag_2, lag_1, prediction]
            })
            st.bar_chart(chart_data.set_index('Time'))

elif page == "About":
    st.title("About Project")
    st.write("""
    ### End-to-End Traffic Prediction System
    
    This system uses Machine Learning (Random Forest) to predict traffic congestion based on historical data, weather, and time patterns.
    
    **Features:**
    - Synthetic Data Generation (mimicking real-world sensors)
    - Data Preprocessing & Feature Engineering (Lag features)
    - ML Model Training
    - Interactive Dashboard for Real-time insights
    
    **Tech Stack:**
    - Python, Streamlit, Scikit-Learn, Pandas, Plotly
    """)
