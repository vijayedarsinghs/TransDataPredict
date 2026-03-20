import pandas as pd
import numpy as np

# Generate synthetic radar data
np.random.seed(42)
n_samples = 10020
time = pd.date_range(start="2023-01-01", periods=n_samples, freq="s")

# Simulate velocity (smooth trend + noise)
velocity = 150 + 0.1 * np.arange(n_samples) + np.random.normal(0, 0.5, n_samples)

# Simulate azimuth (periodic + drift)
azimuth = 45 + 0.1 * np.sin(np.arange(n_samples) * 0.1) + 0.01 * np.arange(n_samples)

# Simulate elevation (decaying periodic)
elevation = 10 + 2 * np.sin(np.arange(n_samples) * 0.05) * np.exp(-0.0001 * np.arange(n_samples))

# Create DataFrame
df = pd.DataFrame({
    "time": time,
    "velocity": velocity,
    "azimuth": azimuth,
    "elevation": elevation
})

# Save to CSV
df.to_csv("radar_data.csv", index=False)
print("Generated radar_data.csv")