import time
from array import array
import emlearn_fft

N = 65536

def x_at(i):
    return ((i * 37) % 2001 - 1000) / 32768

re = array('f', bytes(4 * N))
im = array('f', bytes(4 * N))
for i in range(N):
    re[i] = x_at(i)

fft = emlearn_fft.FFT(N)
emlearn_fft.fill(fft, N)

t0 = time.ticks_us()
fft.run(re, im)
t1 = time.ticks_us()
print('emlearn fft ms', time.ticks_diff(t1, t0) / 1000)
print('bin 5', re[5], im[5])