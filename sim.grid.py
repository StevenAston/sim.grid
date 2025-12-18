import pandas as pd
import pandapower as pp
import pandapower.control as control
import pandapower.timeseries as timeseries
from pandapower.timeseries.data_sources.frame_data import DFData
import numpy as np

# ==========================================
# 1. THE PHYSICS ENGINES (Helper Functions)
# ==========================================

def simulate_solar_output(irradiance_ghi, temp_c, capacity_mw):
	"""
	Approximates PV output. In a real app, use 'pvlib' for full physics
	(AOI, spectral loss, temperature coefficient).
	"""
	# Simple efficiency model: 0.2% loss per degree C above 25
	temp_loss = 1 - 0.002 * (temp_c - 25)
	# Standard Testing Conditions (STC) irradiance is 1000 W/m2
	output_mw = capacity_mw * (irradiance_ghi / 1000.0) * temp_loss
	return max(0, output_mw) # No negative generation

# ==========================================
# 2. THE SIMULATION ENGINE
# ==========================================

class GridSimulation:
	def __init__(self, grid_name="Ontario_Microgrid_Pilot"):
		# Initialize an empty network
		self.net = pp.create_empty_network()
		self.results = []
		self._build_network()

	def _build_network(self):
		"""
		Define the topology. 
		For this demo: A 20kV grid stepping down to 480V for a facility.
		"""
		# 1. External Grid Connection (The "Hydro" connection)
		self.bus_grid = pp.create_bus(self.net, vn_kv=20.0, name="Grid Connection")
		pp.create_ext_grid(self.net, self.bus_grid, vm_pu=1.02, name="Main Grid")

		# 2. The Facility Bus (480V)
		self.bus_facility = pp.create_bus(self.net, vn_kv=0.48, name="Facility 480V")

		# REPLACES: pp.create_transformer(self.net, ..., std_type="...")
		pp.create_transformer_from_parameters(
			self.net, 
			hv_bus=self.bus_grid, 
			lv_bus=self.bus_facility, 
			sn_mva=1.0,		 # 1 MVA capacity
			vn_hv_kv=20.0,	  # Primary Voltage
			vn_lv_kv=0.48,	  # Secondary Voltage (480V) !!
			vkr_percent=1.5,	# Real part of impedance (losses)
			vk_percent=5.0,	 # Short circuit impedance (voltage sag)
			pfe_kw=2.0,		 # Iron losses
			i0_percent=0.5,	 # Open loop current
			name="480V Tx"  
		)

		# 4. Assets
		# Load (The building consumption) - Placeholder value, will be updated by time series
		self.load_id = pp.create_load(self.net, self.bus_facility, p_mw=0, q_mvar=0, name="Plant Load")
		
		# Solar Generator
		self.sgen_id = pp.create_sgen(self.net, self.bus_facility, p_mw=0, q_mvar=0, name="Rooftop Solar")

		# Storage (Modeled as a static generator that can be positive or negative)
		self.storage_id = pp.create_sgen(self.net, self.bus_facility, p_mw=0, name="Battery ESS")

	def run_simulation(self, weather_data, load_profile, simulation_steps=24):
		"""
		Stepping through time.
		weather_data: DataFrame with 'ghi', 'temp_c'
		load_profile: DataFrame with 'p_mw'
		"""
		print(f"Starting simulation for {simulation_steps} time steps...")
		
		for t in range(simulation_steps):
			# A. GET DATA FOR THIS TICK
			ghi = weather_data.at[t, 'ghi']
			temp = weather_data.at[t, 'temp']
			load_mw = load_profile.at[t, 'p_mw']
			
			# B. CALCULATE GENERATION PHYSICS
			# Assume 0.5 MW Solar Capacity
			solar_mw = simulate_solar_output(ghi, temp, capacity_mw=0.5)
			
			# C. SIMPLE BATTERY LOGIC (Rule-based)
			# If solar > load, charge battery (negative generation). 
			# If load > solar, discharge (positive generation).
			net_load = load_mw - solar_mw
			battery_power = 0
			if net_load < 0:
				battery_power = -1 * min(abs(net_load), 0.1) # Max charge 100kW
			elif net_load > 0:
				battery_power = min(net_load, 0.1) # Max discharge 100kW
			
			# D. UPDATE GRID STATE
			self.net.load.at[self.load_id, 'p_mw'] = load_mw
			self.net.sgen.at[self.sgen_id, 'p_mw'] = solar_mw
			self.net.sgen.at[self.storage_id, 'p_mw'] = battery_power

			# E. SOLVE POWER FLOW (Newton-Raphson)
			try:
				pp.runpp(self.net)
				
				# F. EXTRACT DETAILED METRICS
				# Voltage at 480V bus
				v_pu = self.net.res_bus.at[self.bus_facility, 'vm_pu']
				v_real = v_pu * 480.0 # Convert per-unit to Volts
				
				# Current through Transformer (HV side)
				i_ka = self.net.res_trafo.at[0, 'i_hv_ka']
				i_amps = i_ka * 1000
				
				# Active Power flow from Grid
				p_grid = self.net.res_ext_grid.at[0, 'p_mw']

				self.results.append({
					"timestep": t,
					"Hour": t % 24,
					"GHI (W/m2)": round(ghi, 1),
					"Voltage (V)": round(v_real, 2),
					"Current (A)": round(i_amps, 1),
					"Solar (kW)": round(solar_mw * 1000, 1),
					"Grid Power (kW)": round(p_grid * 1000, 1)
				})

			except pp.LoadflowNotConverged:
				print(f"Step {t}: Power flow failed to converge!")

		return pd.DataFrame(self.results)

# ==========================================
# 3. EXECUTION MOCKUP
# ==========================================

# Mocking 24 hours of data (Ontario Summer Day)
# In reality, you would load this from the NASA/ERA5 CSVs
steps = 24
mock_weather = pd.DataFrame({
	'ghi': [0,0,0,0,0,50,200,400,600,800,950,1000,950,800,600,400,200,50,0,0,0,0,0,0],
	'temp': [15,14,14,13,13,14,16,18,22,24,26,27,28,29,28,26,24,22,20,19,18,17,16,15]
})
# Mocking a commercial load profile (Peaks during day)
mock_load = pd.DataFrame({
	'p_mw': [0.1]*6 + [0.3]*12 + [0.1]*6 
})

# Run
sim = GridSimulation()
results = sim.run_simulation(mock_weather, mock_load, simulation_steps=steps)

# Display specific columns as requested
print(results[['Hour', 'Voltage (V)', 'Current (A)', 'Grid Power (kW)', 'Solar (kW)']].to_string(index=False))