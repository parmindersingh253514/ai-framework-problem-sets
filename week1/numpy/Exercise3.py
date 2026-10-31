import numpy as np

# Create a 2x3x3 array with random integers between 1 and 10
arr_3d = np.random.randint(1, 10, size=(2, 3, 3))

# Sum along the last axis (axis 2 or axis -1)
sum_last_axis = np.sum(arr_3d, axis=-1)

# Flatten to a 1D array
flattened = arr_3d.flatten()

print("Original 2x3x3 Array:\n", arr_3d)
print("\nSum along last axis (Shape: 2x3):\n", sum_last_axis)
print("\nFlattened 1D Array:\n", flattened)