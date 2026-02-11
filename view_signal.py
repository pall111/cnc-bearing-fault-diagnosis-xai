"""import scipy.io
import matplotlib.pyplot as plt

# load .mat file
mat = scipy.io.loadmat("data/raw/IR007_1_110.mat")

# extract drive-end vibration signal
signal = mat["X110_DE_time"].flatten()

# plot first 5000 samples
plt.plot(signal[:5000])
plt.title("Inner Race Fault Vibration Signal")
plt.xlabel("Sample")
plt.ylabel("Amplitude")
plt.show()"""

import scipy.io

mat = scipy.io.loadmat("data/raw/IR007_1_110.mat")

print("Keys in this .mat file:")
for key in mat.keys():
    print(key)
