import numpy as np

# a = np.array([1, 2, 3])             # 1D array
# b = np.array([[1, 2], [3, 4]])      # 2D array (matrix)

# print(a)            # [1 2 3]
# print(b)            # [[1 2] [3 4]]

# print(b.shape)      # (2, 2)
# print(b.dtype)      # int64 (or int32 depending on OS)
# print(b.ndim)       # 2 (2D)

# print(np.zeros((2, 3)))             # 2x3 array of 0s
# print(np.ones((3, 2)))              # 3x2 array of 1s
# print(np.eye(3))                    # 3x3 identity matrix
# print(np.arange(0, 10, 2))          # [0, 2, 4, 6, 8]
# print(np.linspace(0, 1, 5))         # [0. 0.25 0.5 0.75 1.]

# arr = np.array([10, 20, 30, 40, 50])
# print(arr[1:4])              # [20 30 40]
# print(arr[::-1])             # [50 40 30 20 10] (reverse)

# mat = np.array([[1, 2, 3],
#                 [4, 5, 6]])
# print(mat[1, 2])             # 6
# print(mat[:, 1])             # [2 5] (2nd column)

# x = np.array([1, 2, 3])
# print(x + 5)                 # [6 7 8]
# print(x * 2)                 # [2 4 6]
# print(np.sqrt(x))            # [1.         1.41421356 1.73205081]

# A = np.array([[1, 2],
#               [3, 4]])

# B = np.array([[5, 6],
#               [7, 8]])

# print(np.dot(A, B))          # Matrix multiplication
# print(A.T)                   # Transpose

# x = np.array([1, 2, 3, 4, 5])
# mask = x > 2                 # [False False  True  True  True]
# print(x[mask])               # [3 4 5]

# Create a 5x5 matrix of random integers between 10 and 99
matrix = np.random.randint(10, 100, size=(5, 5))
print("Original Matrix:\n", matrix)

# Task 1: Replace all even numbers in the matrix with 0
even_zeroed = np.where(matrix % 2 == 0, 0, matrix)
print("\nEven Numbers Replaced with 0:\n", even_zeroed)

# | Operation            | `axis` value | Description      |
# | -------------------- | ------------ | ---------------- |
# | `array.mean(axis=0)` | 0            | Column-wise mean(vertical)   |
# | `array.mean(axis=1)` | 1            | Row-wise mean(horizontal)    |
# Task 2: Calculate column-wise mean of the new matrix
col_mean = even_zeroed.mean(axis=0)
print("\nColumn-wise Mean:\n", col_mean)
