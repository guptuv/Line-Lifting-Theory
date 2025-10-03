import numpy as np

# create array
arr = np.array([2, 4, 6, 8, 10])

# calculate mean
mean = np.mean(arr)

# calculate standard deviation
std_dev = np.std(arr)

print("Array:", arr)
print("Mean:", mean)
print("Standard Deviation:", std_dev)

arr= np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("Original Array:\n", arr)
trans=arr.T
print(trans)
