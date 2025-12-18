import requests
import pandas as pd
import os
import time

# Ontario's Strategic Energy Coordinates
ZONES = {
	"Bruce_West":  {"lat": 44.32, "lon": -81.60}, # Windy, Nuclear
	"Windsor_South": {"lat": 42.31, "lon": -83.04}, # Sunny
	"Toronto_Central": {"lat": 43.65, "lon": -79.38}  # High Load
}

def fetch_zone_weather(year=2023):
	base = "https://power.larc.nasa.gov/api/temporal/hourly/point"
	params = "ALLSKY_SFC_SW_DWN,T2M,WS10M,WS50M" # Added 50m wind for big turbines
	
	dfs = []
	
	print(f"Fetching Zonal Data for {year}...")
	
	for name, coords in ZONES.items():
		print(f"   -> {name}...", end=" ", flush=True)
		url = (f"{base}?parameters={params}&community=RE"
			   f"&longitude={coords['lon']}&latitude={coords['lat']}"
			   f"&start={year}0101&end={year}1231&format=JSON")
		
		try:
			r = requests.get(url, timeout=60)
			data = r.json()['properties']['parameter']
			
			df = pd.DataFrame({
				f'{name}_ghi': data['ALLSKY_SFC_SW_DWN'],
				f'{name}_temp': data['T2M'],
				f'{name}_wind_10m': data['WS10M'],
				f'{name}_wind_50m': data['WS50M']
			})
			
			# Clean Index
			df.index = pd.to_datetime(df.index, format='%Y%m%d%H')
			dfs.append(df)
			print("Done.")
			time.sleep(1) # Be nice to API
			
		except Exception as e:
			print(f"Error: {e}")

	# Merge all zones into one wide Master CSV
	print("Merging datasets...")
	master_df = pd.concat(dfs, axis=1)
	
	# Fill gaps
	master_df = master_df.replace(-999, float('nan')).interpolate().fillna(0)
	
	master_df.to_csv("ontario_backbone_weather.csv")
	print("Saved to ontario_backbone_weather.csv")

if __name__ == "__main__":
	fetch_zone_weather(2023)