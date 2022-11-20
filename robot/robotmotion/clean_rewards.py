
# file1 = open('random_log_3', 'r')
# file1 = open('../../LOG_DIRECTORY/ba7d34-seed0/logs', 'r')
file1 = open('../../LOG_DIRECTORY/e6cae4-seed0/logs_trained_with_noise', 'r')
Lines = file1.readlines()
file1.close()

lst = []
for line in Lines:
    if line.startswith('iter'):
        reward = line.split('|')[1]
        lst.append(float(reward.split()[-1]))

# import matplotlib.pyplot as plt


import numpy as np
from scipy.signal import butter, lfilter, freqz
import matplotlib.pyplot as plt


def butter_lowpass(cutoff, fs, order=5):
    return butter(order, cutoff, fs=fs, btype='low', analog=False)

def butter_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = lfilter(b, a, data)
    return y


# Filter requirements.
order = 6
fs = 30.0       # sample rate, Hz
cutoff = 1  # desired cutoff frequency of the filter, Hz

# Get the filter coefficients so we can check its frequency response.
b, a = butter_lowpass(cutoff, fs, order)

# Plot the frequency response.
w, h = freqz(b, a, fs=fs, worN=8000)
y = butter_lowpass_filter(lst, cutoff, fs, order)


plt.figure('Return')
plt.title('Return Vs. Iteration')
plt.plot(lst)
# plt.plot(y)
plt.show()
# print(lst)