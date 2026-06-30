import numpy as np

# Path to the .npy file
file_path = r"G:\C\venv\pro\data\chips\chip_000\power.npy"  # change path if needed

# Load the data
data = np.load(file_path, allow_pickle=True)

# Print basic info
print("Type of data:", type(data))
print("Shape:", getattr(data, "shape", "No shape attribute"))
print("\nDecoded Data:\n")

# Print the actual contents
print(data)