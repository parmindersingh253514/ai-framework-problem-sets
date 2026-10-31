import numpy as np

# Create 3x3 array
arr = np.random.rand(3, 3)

# Calculate mean of each column (axis=0)
col_mean = np.mean(arr, axis=0)

# Subtract mean using NumPy broadcasting
normalized_arr = arr - col_mean

print("Original Array:\n", arr)
print("\nColumn Means:", col_mean)
print("\nNormalized Array (Zero-centered columns):\n", normalized_arr)