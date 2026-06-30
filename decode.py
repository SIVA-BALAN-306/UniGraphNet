"""
Quick utility to inspect .npy files.

Use this to debug and visualize numpy arrays saved from the data generator.
Just update the file_path below and run: python decode.py
"""

import numpy as np

# Update this path to inspect a different .npy file
file_path = "data/chips/chip_000/power.npy"

# Load and display the data
data = np.load(file_path, allow_pickle=True)

# Print basic info
print("Type of data:", type(data))
print("Shape:", getattr(data, "shape", "No shape attribute"))
print("\nDecoded Data:\n")

# Print the actual contents
print(data)
