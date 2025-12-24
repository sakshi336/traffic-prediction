# Traffic Prediction & Optimization System 🚦

## Overview
This project is an end-to-end Traffic Prediction and Optimization System designed to forecast traffic congestion and suggest optimization strategies. It utilizes a machine learning model (Random Forest) trained on synthetic traffic data to predict future traffic volume based on time, weather, and historical patterns.

## Features
-   **Synthetic Data Generation**: Simulates realistic traffic patterns including peak hours, weekends, holidays, and weather effects.
-   **Traffic Prediction**: Predicts traffic volume using a Random Forest Regressor.
-   **Optimization Strategies**: Suggests traffic management actions (e.g., adjusting traffic light duration) based on predicted congestion levels.
-   **Interactive Dashboard**: A user-friendly Streamlit interface for real-time monitoring and prediction.

## Project Structure
```
traffic-prediction/
├── app/
│   └── main.py            # Streamlit Dashboard application
├── data/
│   └── traffic_data.csv   # Traffic dataset (generated)
├── models/
│   └── traffic_model.joblib # Trained ML model
├── src/
│   ├── generate_data.py   # Script to generate synthetic data
│   ├── model.py           # Script to train the model
│   └── preprocessing.py   # Feature engineering pipeline
└── requirements.txt       # Project dependencies
```

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/sakshi336/traffic-prediction.git
    cd traffic-prediction
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Generate Data (Optional if csv exists):**
    ```bash
    python src/generate_data.py
    ```

4.  **Train Model:**
    ```bash
    python src/model.py
    ```

## Usage

**Run the Dashboard:**
```bash
streamlit run app/main.py
```

Navigate to `http://localhost:8501` in your browser.

## Technologies Used
-   **Python**: Core programming language.
-   **Pandas & NumPy**: Data manipulation and numerical operations.
-   **Scikit-Learn**: Machine learning model implementation.
-   **Streamlit**: Web application framework for the dashboard.
-   **Plotly**: Interactive visualizations.

## License
MIT
