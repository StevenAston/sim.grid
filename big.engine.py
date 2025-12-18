import pandapower as pp
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# ==========================================
# 1. DETAILED CONFIGURATION
# ==========================================
CONFIG = {
    "grid_settings": {
        "base_mva": 1000.0,
        "grid_name": "Ontario_Detailed_Model"
    },
    "buses": [
        {"id": 0, "name": "Bruce_Node", "vn_kv": 500, "zone": "Bruce_West"},
        {"id": 1, "name": "Windsor_Node", "vn_kv": 500, "zone": "Windsor_South"},
        {"id": 2, "name": "GTA_North_East_Node", "vn_kv": 500, "zone": "Toronto_Central"},
        {"id": 3, "name": "Niagara_Node", "vn_kv": 500, "zone": "Toronto_Central"}
    ],
    "lines": [
        {"from_bus": 0, "to_bus": 2, "length_km": 180, "name": "Bruce-to-GTA", "code": "Super_Corridor"},
        {"from_bus": 1, "to_bus": 2, "length_km": 350, "name": "Windsor-to-GTA", "code": "Super_Corridor"},
        {"from_bus": 3, "to_bus": 2, "length_km": 100, "name": "Niagara-to-GTA", "code": "Super_Corridor"}
    ],
    "generators": [
        # --- NUCLEAR BASE LOAD ---
        { "name": "Bruce_NPP", "bus": 0, "type": "nuclear", "p_mw": 5200 }, # MCR Adjusted
        { "name": "Darlington_Pickering", "bus": 2, "type": "nuclear", "p_mw": 6600 }, # Darl (3500) + Pick (3100)
        
        # --- HYDRO (BASE + FLEX) ---
        # Note: Moved Eastern/Northern Hydro to Bus 2 (GTA/East) to avoid Bruce congestion
        { "name": "Niagara_Hydro_Beck", "bus": 3, "type": "hydro", "p_mw": 2000 }, # De-rated slightly for realism
        { "name": "Hydro_RHSaunders", "bus": 2, "type": "hydro", "p_mw": 1045 },
        { "name": "Hydro_DesJoachims", "bus": 2, "type": "hydro", "p_mw": 429 },
        { "name": "Hydro_AbitibiCanyon", "bus": 2, "type": "hydro", "p_mw": 349 },
        { "name": "Hydro_LowerNotch", "bus": 2, "type": "hydro", "p_mw": 274 },
        { "name": "Hydro_SmokyFalls", "bus": 2, "type": "hydro", "p_mw": 268 },
        { "name": "Hydro_OttoHolden", "bus": 2, "type": "hydro", "p_mw": 243 },
        { "name": "Hydro_Wells", "bus": 2, "type": "hydro", "p_mw": 239 },
        { "name": "Hydro_Kipling", "bus": 2, "type": "hydro", "p_mw": 233 },
        { "name": "Hydro_OtterRapids", "bus": 2, "type": "hydro", "p_mw": 182 },
        { "name": "Hydro_Stewartville", "bus": 2, "type": "hydro", "p_mw": 182 },
        { "name": "Hydro_BarrettChute", "bus": 2, "type": "hydro", "p_mw": 176 },
        { "name": "Hydro_MountainChute", "bus": 2, "type": "hydro", "p_mw": 170 },
        { "name": "Hydro_AubreyFalls", "bus": 2, "type": "hydro", "p_mw": 162 },
        { "name": "Hydro_Chenaux", "bus": 2, "type": "hydro", "p_mw": 144 },
        { "name": "Hydro_DeCewFallsII", "bus": 3, "type": "hydro", "p_mw": 144 }, # Near Niagara
        { "name": "Hydro_PinePortage", "bus": 2, "type": "hydro", "p_mw": 142 },
        { "name": "Hydro_Harmon", "bus": 2, "type": "hydro", "p_mw": 141 },
        { "name": "Hydro_LittleLong", "bus": 2, "type": "hydro", "p_mw": 133 },

        # --- RENEWABLES ---
        { "name": "Bruce_Wind_Farm", "bus": 0, "type": "wind", "capacity_mw": 3500, "hub_height_m": 80 },
        { "name": "Windsor_Solar", "bus": 1, "type": "solar", "capacity_mw": 1500 },
        
        # --- GAS PEAKERS (DISPATCHABLE) ---
        # Note: p_mw here is CAPACITY. They start at 0 and ramp up as needed.
        { "name": "Gas_Lennox", "bus": 2, "type": "gas", "p_mw": 2100 },
        { "name": "Gas_Greenfield", "bus": 2, "type": "gas", "p_mw": 1005 },
        { "name": "Gas_Napanee", "bus": 2, "type": "gas", "p_mw": 900 },
        { "name": "Gas_Goreway", "bus": 2, "type": "gas", "p_mw": 874 },   
        { "name": "Gas_HaltonHills", "bus": 2, "type": "gas", "p_mw": 683 },  
        { "name": "Gas_StClair", "bus": 2, "type": "gas", "p_mw": 577 },
        { "name": "Gas_BrightonBeach", "bus": 2, "type": "gas", "p_mw": 570 },
        { "name": "Gas_Portlands", "bus": 2, "type": "gas", "p_mw": 562 },
        { "name": "Gas_Sarnia", "bus": 2, "type": "gas", "p_mw": 506 },
        { "name": "Gas_York", "bus": 2, "type": "gas", "p_mw": 393 },
        { "name": "Gas_GreenfieldSouth", "bus": 2, "type": "gas", "p_mw": 280 },
        { "name": "Gas_Other", "bus": 2, "type": "gas", "p_mw": 1529 },

    ],
    "loads": [
        # Adjusted Load upwards slightly to account for the new Gen capacity
        { "name": "GTA_Consumption", "bus": 2, "base_mw": 15000 },
        { "name": "Industrial_West", "bus": 1, "base_mw": 3500 }
    ]
}

# ==========================================
# 2. THE ENGINE
# ==========================================
class OntarioGrid:
    def __init__(self, config):
        self.conf = config
        self.net = pp.create_empty_network()
        self.bus_map = {}
        self.gen_map = []
        self.load_map = []
        self._build_network()

    def _build_network(self):
        self.net.sn_mva = self.conf['grid_settings'].get('base_mva', 1000.0)

        for bus in self.conf['buses']:
            idx = pp.create_bus(self.net, vn_kv=bus['vn_kv'], name=bus['name'])
            self.bus_map[bus['id']] = {"idx": idx, "zone": bus['zone']}
        
        # Slack Bus (Niagara US Interconnect)
        niagara_idx = self.bus_map[3]['idx']
        pp.create_ext_grid(self.net, niagara_idx, vm_pu=1.0, name="US_Interconnect")

        std_types = {
            "Super_Corridor": {
                "r_ohm_per_km": 0.005, "x_ohm_per_km": 0.05, 
                "c_nf_per_km": 20.0, "max_i_ka": 50.0 
            }
        }
        
        for line in self.conf['lines']:
            b_from = self.bus_map[line['from_bus']]['idx']
            b_to = self.bus_map[line['to_bus']]['idx']
            params = std_types["Super_Corridor"]
            pp.create_line_from_parameters(self.net, b_from, b_to, line['length_km'],
                params['r_ohm_per_km'], params['x_ohm_per_km'], params['c_nf_per_km'], 
                params['max_i_ka'], name=line['name'])

        for gen in self.conf['generators']:
            bus_idx = self.bus_map[gen['bus']]['idx']
            idx = pp.create_sgen(self.net, bus_idx, p_mw=0, name=gen['name'])
            self.gen_map.append({"idx": idx, "data": gen})

        for load in self.conf['loads']:
            bus_idx = self.bus_map[load['bus']]['idx']
            idx = pp.create_load(self.net, bus_idx, p_mw=0, name=load['name'])
            self.load_map.append({"idx": idx, "data": load})

    def run_simulation(self, weather_file):
        print("Loading Ontario Weather...")
        if not os.path.exists(weather_file):
            raise FileNotFoundError(f"Missing {weather_file}")

        df_weather = pd.read_csv(weather_file, index_col=0, parse_dates=True)
        results = []
        
        # Physics Helper
        def get_wind(speed, cap, height):
            if speed < 3 or speed > 25: return 0
            hub_speed = speed * ((height/10.0)**0.14)
            if hub_speed > 12: return cap
            return cap * ((hub_speed - 3) / (12 - 3))**3

        print(f"Simulating Detailed Grid ({len(df_weather)} hours)...")
        
        for ts, row in tqdm(df_weather.iterrows(), total=len(df_weather)):
            
            # --- 1. CALCULATE BASE GENERATION (Nuclear, Hydro, Wind, Solar) ---
            current_base_gen = 0
            
            # Reset Gas to 0 first
            for gen_obj in self.gen_map:
                if gen_obj['data']['type'] == 'gas':
                    self.net.sgen.at[gen_obj['idx'], 'p_mw'] = 0

            # Update Renewables & Base
            for gen_obj in self.gen_map:
                gdata = gen_obj['data']
                idx = gen_obj['idx']
                zone_name = self.bus_map[gdata['bus']]['zone']
                
                p_mw = 0
                if gdata['type'] == 'nuclear' or gdata['type'] == 'hydro':
                    p_mw = gdata['p_mw']
                elif gdata['type'] == 'wind':
                    w = row.get(f"{zone_name}_wind_50m", row.get(f"{zone_name}_wind_10m", 0))
                    p_mw = get_wind(w, gdata['capacity_mw'], gdata['hub_height_m'])
                elif gdata['type'] == 'solar':
                    ghi = row.get(f"{zone_name}_ghi", 0)
                    p_mw = gdata['capacity_mw'] * (ghi / 1000.0)
                
                # Apply to grid (non-gas only)
                if gdata['type'] != 'gas':
                    self.net.sgen.at[idx, 'p_mw'] = p_mw
                    current_base_gen += p_mw

            # --- 2. CALCULATE LOAD ---
            current_load = 0
            hour_factor = 1.0 + 0.3 * np.sin((ts.hour - 6) * np.pi / 12)
            season_factor = 1.2 if (ts.month < 3 or ts.month > 11) else 0.9
            
            for load_obj in self.load_map:
                base = load_obj['data']['base_mw']
                actual = base * hour_factor * season_factor
                self.net.load.at[load_obj['idx'], 'p_mw'] = actual
                current_load += actual

            # --- 3. DISPATCH GAS (Fill the Gap) ---
            deficit = current_load - current_base_gen
            gas_used = 0
            
            if deficit > 0:
                # Find gas plants
                gas_plants = [g for g in self.gen_map if g['data']['type'] == 'gas']
                # Sort by size (or efficiency if we had that data) - assume larger is cheaper
                gas_plants.sort(key=lambda x: x['data']['p_mw'], reverse=True)
                
                for gp in gas_plants:
                    if gas_used >= deficit: break
                    
                    capacity = gp['data']['p_mw'] # This is max capacity
                    needed = deficit - gas_used
                    dispatch = min(capacity, needed)
                    
                    self.net.sgen.at[gp['idx'], 'p_mw'] = dispatch
                    gas_used += dispatch

            # --- 4. SOLVE ---
            try:
                pp.runpp(self.net)
                
                # Import means we used all Gas and STILL have a deficit
                # Export means we have excess Nuclear/Wind
                net_import = self.net.res_ext_grid.at[0, 'p_mw'] # Positive = Grid Supply (Import)
                
                results.append({
                    "Time": ts,
                    "Total Load (MW)": round(current_load),
                    "Nuclear (MW)": 5200 + 6600,
                    "Hydro (MW)": round(sum(g['data']['p_mw'] for g in self.gen_map if g['data']['type']=='hydro')),
                    "Wind+Solar (MW)": round(current_base_gen - (5200+6600+6400)), # Approx
                    "Gas Used (MW)": round(gas_used),
                    "Import Needed (MW)": round(max(0, net_import))
                })
                
            except pp.LoadflowNotConverged:
                pass

        return pd.DataFrame(results)

# ==========================================
# 3. EXECUTION
# ==========================================
if __name__ == "__main__":
    try:
        sim = OntarioGrid(CONFIG)
        res = sim.run_simulation("ontario_backbone_weather.csv")
        
        print("\n--- DETAILED GRID REPORT ---")
        print(res.describe())
        
        # Analyze Gas Usage
        print("\n--- GAS PEAKER USAGE ---")
        gas_hours = res[res["Gas Used (MW)"] > 100]
        print(f"Gas plants were active for {len(gas_hours)} hours ({len(gas_hours)/8760:.1%}) of the year.")
        print(f"Max Gas Demand: {res['Gas Used (MW)'].max()} MW")
        
        # Analyze Imports
        print("\n--- IMPORT / DEFICIT ---")
        imports = res[res["Import Needed (MW)"] > 100]
        print(f"Imports required for {len(imports)} hours.")
        print(f"Max Import: {res['Import Needed (MW)'].max()} MW")

        res.to_csv("ontario_detailed_results.csv")
        print("\nSaved to ontario_detailed_results.csv")
            
    except Exception as e:
        print(f"ERROR: {e}")