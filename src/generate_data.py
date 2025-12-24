import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_traffic_data(output_path='data/traffic_data.csv'):
    print("Generating synthetic traffic data...")
    
    # Settings
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2023, 12, 31, 23, 0, 0)
    junctions = [1, 2, 3, 4]
    
    data = []
    
    current_date = start_date
    while current_date <= end_date:
        is_weekend = current_date.weekday() >= 5
        hour = current_date.hour
        month = current_date.month
        
        # Base traffic pattern
        # Morning peak: 7-9 AM, Evening peak: 5-7 PM
        if is_weekend:
            base_traffic = 20 + 10 * np.sin((hour - 12) / 24 * 2 * np.pi) # Simpler curve for weekends
        else:
            # Dual peak for weekdays
            if 7 <= hour <= 9 or 17 <= hour <= 19:
                base_traffic = 80 + random.randint(-10, 20)
            elif 10 <= hour <= 16:
                base_traffic = 40 + random.randint(-5, 10)
            else:
                base_traffic = 10 + random.randint(-2, 5)
        
        # Seasonality (more traffic in summer/holidays potentially, or bad weather in winter)
        season_factor = 1.0
        if month in [12, 1, 2]: # Winter
            season_factor = 0.9
        elif month in [6, 7, 8]: # Summer
            season_factor = 1.1
            
        for junction in junctions:
            # Junction specific variation
            junction_factor = {1: 1.0, 2: 0.8, 3: 1.5, 4: 0.5}[junction]
            
            # Weather simulation
            # 0: Clear, 1: Cloudy, 2: Rain, 3: Snow
            weather = 0
            temp = 20
            if month in [12, 1, 2]:
                temp = random.randint(-5, 10)
                weather = random.choices([0, 1, 2, 3], weights=[0.4, 0.3, 0.2, 0.1])[0]
            elif month in [6, 7, 8]:
                temp = random.randint(20, 35)
                weather = random.choices([0, 1, 2, 3], weights=[0.7, 0.2, 0.1, 0.0])[0]
            else:
                temp = random.randint(10, 25)
                weather = random.choices([0, 1, 2, 3], weights=[0.5, 0.3, 0.2, 0.0])[0]
            
            # Weather impact on traffic (Rain/Snow slows down -> higher density or lower flow? 
            # Usually prediction targets "Volume". Bad weather might decrease volume due to people staying home 
            # OR increase "congestion" (time). Let's assume we predict Volume.
            weather_factor = 1.0
            if weather >= 2: # Rain or Snow
                weather_factor = 0.8 # Less cars
                
            # Holiday (Simplified)
            is_holiday = False
            if month == 12 and current_date.day == 25:
                is_holiday = True
            if month == 1 and current_date.day == 1:
                is_holiday = True
                
            holiday_factor = 0.6 if is_holiday else 1.0
            
            # Calculate final vehicles
            vehicles = int(base_traffic * season_factor * junction_factor * weather_factor * holiday_factor)
            # Add noise
            vehicles = max(0, vehicles + int(np.random.normal(0, 5)))
            
            data.append({
                'DateTime': current_date,
                'Junction': junction,
                'Vehicles': vehicles,
                'Weather': weather,
                'Temperature': temp,
                'IsHoliday': 1 if is_holiday else 0,
                'ID': f"{current_date.strftime('%Y%m%d%H%M')}_{junction}"
            })
            
        current_date += timedelta(hours=1)
        
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path} with {len(df)} rows.")

if __name__ == "__main__":
    generate_traffic_data()
