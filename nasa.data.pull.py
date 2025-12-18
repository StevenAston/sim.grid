import requests
import pandas as pd
import time
import os

# ==========================================
# CONFIGURATION
# ==========================================
LAT = 43.6532  # Toronto
LON = -79.3832
START_YEAR = 2000
END_YEAR = 2023 
CACHE_DIR = "weather_cache"  # Folder to store individual years
FINAL_OUTPUT = "ontario_weather_25yr_history.csv"

def fetch_year(year, lat, lon):
    """Fetches a single year from NASA POWER"""
    base = "https://power.larc.nasa.gov/api/temporal/hourly/point"
    params = "ALLSKY_SFC_SW_DWN,T2M,WS10M"
    start = f"{year}0101"
    end = f"{year}1231"
    
    url = f"{base}?parameters={params}&community=RE&longitude={lon}&latitude={lat}&start={start}&end={end}&format=JSON"
    
    try:
        r = requests.get(url, timeout=60)
        if r.status_code != 200:
            print(f"   [!] HTTP {r.status_code}")
            return None
            
        data = r.json()['properties']['parameter']
        
        # Structure into DataFrame
        df = pd.DataFrame({
            'ghi': data['ALLSKY_SFC_SW_DWN'],
            'temp_c': data['T2M'],
            'wind_m_s': data['WS10M']
        })
        
        # Cleanup Index and Data
        df.index = pd.to_datetime(df.index, format='%Y%m%d%H')
        df = df.replace(-999, float('nan'))
        df = df.interpolate(method='linear').fillna(0)
        
        return df
        
    except Exception as e:
        print(f"   [!] Error: {e}")
        return None

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    # 1. Create cache directory if it doesn't exist
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)
        print(f"Created directory: {CACHE_DIR}")

    print(f"Starting Download Pipeline ({START_YEAR}-{END_YEAR})")
    print(f"Saving incremental files to: {CACHE_DIR}/")
    print("-" * 50)

    # 2. Download Loop
    for year in range(START_YEAR, END_YEAR + 1):
        filename = os.path.join(CACHE_DIR, f"weather_{year}.csv")
        
        # Check if we already have it (Resumability)
        if os.path.exists(filename):
            print(f"[{year}] Found in cache. Skipping download.")
            continue

        print(f"[{year}] Downloading...", end=" ", flush=True)
        
        df_year = fetch_year(year, LAT, LON)
        
        if df_year is not None:
            # IMMEDIATE SAVE
            df_year.to_csv(filename)
            print("Saved.")
        else:
            print("Failed. Skipping.")
        
        # Be nice to NASA servers
        time.sleep(1.5)

    # 3. Final Stitching
    print("-" * 50)
    print("All downloads complete. Stitching master file...")
    
    all_files = []
    # Loop again to load from disk (ensures we pick up cached files too)
    for year in range(START_YEAR, END_YEAR + 1):
        filename = os.path.join(CACHE_DIR, f"weather_{year}.csv")
        if os.path.exists(filename):
            df = pd.read_csv(filename, index_col=0, parse_dates=True)
            all_files.append(df)
            
    if all_files:
        full_history = pd.concat(all_files)
        full_history = full_history.sort_index()
        full_history.to_csv(FINAL_OUTPUT)
        print(f"SUCCESS! Master file created: {FINAL_OUTPUT}")
        print(f"Total Rows: {len(full_history)}")
    else:
        print("No data found to stitch.")