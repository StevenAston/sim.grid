import pandapower as pp
import pandas as pd
import numpy as np
import json

# ==========================================
# 1. PHYSICS MODELS
# ==========================================

def get_solar_mw(ghi, temp_c, capacity_mw, temp_coeff=0.004):
    """
    Standard PV Physics: Efficiency drops as panels get hot.
    """
    # NOCT model approximation
    cell_temp = temp_c + (ghi / 800) * (25) 
    temp_loss = 1 - temp_coeff * (cell_temp - 25)
    # 1000 W/m2 is standard test condition
    output = capacity_mw * (ghi / 1000.0) * temp_loss
    return max(0, output)

def get_wind_mw(wind_speed_10m, capacity_mw, hub_height):
    """
    1. Scales wind from 10m to hub height (Hellmann exponent).
    2. Applies standard turbine power curve.
    """
    if wind_speed_10m == 0: return 0
    
    # Scale wind speed to hub height (Power Law, alpha=0.14 for open terrain)
    wind_hub = wind_speed_10m * ((hub_height / 10.0) ** 0.14)
    
    # Generic Power Curve
    cut_in = 3.0   # m/s
    rated = 12.0   # m/s
    cut_out = 25.0 # m/s
    
    if wind_hub < cut_in or wind_hub > cut_out:
        return 0.0
    elif wind_hub >= rated:
        return capacity_mw
    else:
        # Cubic curve between cut-in and rated
        # Fraction of capacity = ((v - cut_in) / (rated - cut_in))^3
        factor = ((wind_hub - cut_in) / (rated - cut_in)) ** 3
        return capacity_mw * factor

# ==========================================
# 2. THE SIMULATOR
# ==========================================

class DigitalTwin:
    def __init__(self, config_file):
        with open(config_file, 'r') as f:
            self.conf = json.load(f)
        
        self.net = pp.create_empty_network()
        self.asset_map = {} # To store IDs
        self.battery_soc_mwh = 0.5 # Start at 50%
        self._build_grid()

    def _build_grid(self):
        # 1. HV Grid
        hv_bus = pp.create_bus(self.net, vn_kv=self.conf['grid_settings']['grid_voltage_kv'], name="Grid_HV")
        pp.create_ext_grid(self.net, hv_bus, vm_pu=1.02) # Grid sits slightly high
        
        # 2. LV Facility Bus
        tx_conf = self.conf['transformer']
        lv_bus = pp.create_bus(self.net, vn_kv=tx_conf['lv_kv'], name="Facility_Bus")
        
        # 3. Transformer
        pp.create_transformer_from_parameters(
            self.net, hv_bus=hv_bus, lv_bus=lv_bus,
            sn_mva=tx_conf['mva_capacity'],
            vn_hv_kv=tx_conf['hv_kv'],
            vn_lv_kv=tx_conf['lv_kv'],
            vkr_percent=1.0, vk_percent=tx_conf['impedance_percent'],
            pfe_kw=1.0, i0_percent=0.5, name=tx_conf['name']
        )
        
        self.main_bus = lv_bus
        
        # 4. Parse Assets
        for asset in self.conf['assets']:
            if asset['type'] == 'load':
                idx = pp.create_load(self.net, lv_bus, p_mw=asset['p_mw'], name=asset['name'])
                self.asset_map[asset['name']] = {'type': 'load', 'id': idx, 'data': asset}
                
            elif asset['type'] in ['solar', 'wind']:
                idx = pp.create_sgen(self.net, lv_bus, p_mw=0, name=asset['name'])
                self.asset_map[asset['name']] = {'type': asset['type'], 'id': idx, 'data': asset}
                
            elif asset['type'] == 'storage':
                # Battery is modeled as a generator (negative p_mw = charging)
                idx = pp.create_sgen(self.net, lv_bus, p_mw=0, name=asset['name'])
                self.asset_map[asset['name']] = {'type': 'storage', 'id': idx, 'data': asset}
                # Initialize SoC
                self.battery_soc_mwh = asset['capacity_mwh'] * 0.5 

    def run(self, weather_csv_path, limit_hours=None):
        print("Loading Weather Data...")
        df_weather = pd.read_csv(weather_csv_path, index_col=0, parse_dates=True)
        if limit_hours:
            df_weather = df_weather.head(limit_hours)
            
        print(f"Starting simulation for {len(df_weather)} hours...")
        
        results = []
        
        for ts, row in df_weather.iterrows():
            ghi = row['ghi']
            temp = row['temp_c']
            wind = row['wind_m_s']
            
            # --- A. Update Assets based on Physics ---
            current_gen = 0
            current_load = 0
            
            for name, asset in self.asset_map.items():
                if asset['type'] == 'solar':
                    p = get_solar_mw(ghi, temp, asset['data']['capacity_mw'])
                    pp.create_sgen(self.net, self.main_bus, p_mw=p, index=asset['id']) # Update MW
                    current_gen += p
                    
                elif asset['type'] == 'wind':
                    p = get_wind_mw(wind, asset['data']['capacity_mw'], asset['data']['hub_height_m'])
                    self.net.sgen.at[asset['id'], 'p_mw'] = p
                    current_gen += p
                    
                elif asset['type'] == 'load':
                    # Add some random noise to the fixed load for realism
                    base_load = asset['data']['p_mw']
                    actual_load = base_load # Could add randomization here
                    current_load += actual_load
            
            # --- B. Battery Logic (Peak Shaving) ---
            # If Gen > Load: Charge. If Load > Gen: Discharge.
            net_power = current_gen - current_load
            batt_power = 0
            
            batt_asset = next((v for k,v in self.asset_map.items() if v['type'] == 'storage'), None)
            
            if batt_asset:
                cap_mwh = batt_asset['data']['capacity_mwh']
                max_p = batt_asset['data']['max_p_mw']
                
                if net_power > 0: # Excess energy -> Charge
                    # Can we charge? (Not full)
                    if self.battery_soc_mwh < cap_mwh:
                        batt_power = -1 * min(net_power, max_p)
                        # Check if this charge rate would overfill
                        if (self.battery_soc_mwh - batt_power) > cap_mwh:
                             batt_power = -(cap_mwh - self.battery_soc_mwh)
                
                elif net_power < 0: # Deficit -> Discharge
                    # Can we discharge? (Not empty)
                    if self.battery_soc_mwh > 0:
                        needed = abs(net_power)
                        batt_power = min(needed, max_p)
                        # Check if this discharge would drain completely
                        if (self.battery_soc_mwh - batt_power) < 0:
                            batt_power = self.battery_soc_mwh
                
                # Apply to Grid
                self.net.sgen.at[batt_asset['id'], 'p_mw'] = batt_power
                # Update SoC (Simple integration: Power * 1 hour)
                self.battery_soc_mwh -= batt_power # Subtract because discharge is (+), charge is (-)

            # --- C. Solve Grid ---
            try:
                pp.runpp(self.net)
                
                # Voltage
                v_pu = self.net.res_bus.at[self.main_bus, 'vm_pu']
                v_real = v_pu * 480.0
                
                # Grid Import/Export
                p_grid = self.net.res_ext_grid.at[0, 'p_mw']
                
                results.append({
                    "Time": ts,
                    "Voltage (V)": round(v_real, 2),
                    "Net Grid Power (MW)": round(p_grid, 3), # + is Import, - is Export
                    "Solar (MW)": round(self.net.sgen.at[self.asset_map['Rooftop_Array_1']['id'], 'p_mw'], 3),
                    "Wind (MW)": round(self.net.sgen.at[self.asset_map['Small_Turbine']['id'], 'p_mw'], 3),
                    "Battery SoC (%)": round((self.battery_soc_mwh / cap_mwh)*100, 1)
                })
                
            except pp.LoadflowNotConverged:
                results.append({"Time": ts, "Voltage (V)": "ERROR"})

        return pd.DataFrame(results)

# ==========================================
# 3. RUN IT
# ==========================================
if __name__ == "__main__":
    # Ensure you have your JSON and CSV in the folder
    sim = DigitalTwin("system_config.json")
    
    # Run for 1 year (approx 8760 hours) to test
    df_res = sim.run("ontario_weather_25yr_history.csv", limit_hours=8760)
    
    # Show summary statistics
    print("\nSimulation Complete.")
    print("-" * 30)
    print(f"Max Voltage: {df_res['Voltage (V)'].max()} V")
    print(f"Min Voltage: {df_res['Voltage (V)'].min()} V")
    print(f"Total Grid Import: {df_res[df_res['Net Grid Power (MW)'] > 0]['Net Grid Power (MW)'].sum():.2f} MWh")
    print(f"Total Grid Export: {df_res[df_res['Net Grid Power (MW)'] < 0]['Net Grid Power (MW)'].sum() * -1:.2f} MWh")
    
    # Save detailed logs
    df_res.to_csv("simulation_results.csv", index=False)