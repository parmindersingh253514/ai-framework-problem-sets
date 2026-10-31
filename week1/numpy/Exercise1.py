import numpy as np

# Create two 3x2 matrices with random values
A = np.random.rand(3, 2)
B = np.random.rand(3, 2)

# Vertical stack (Result shape: 6x2)
v_stacked = np.vstack((A, B))

# Horizontal stack (Result shape: 3x4)
h_stacked = np.hstack((A, B))

# Row sum (axis=1) and Column sum (axis=0) for horizontally stacked matrix
row_sum = np.sum(h_stacked, axis=1)
col_sum = np.sum(h_stacked, axis=0)

print("Vertically Stacked:\n", v_stacked)
print("\nHorizontally Stacked:\n", h_stacked)
print("\nRow Sums:", row_sum)
print("Column Sums:", col_sum)