import numpy as np

# 1. Create a 5x5 array with random values
arr = np.random.rand(5, 5)

print("Original 5x5 Array:\n", arr)

# 2. Find and replace the maximum value with 0
arr[arr == arr.max()] = 0

print("\nModified Array (Max value replaced with 0):\n", arr)