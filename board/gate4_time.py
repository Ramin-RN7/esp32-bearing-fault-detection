import time
import micropython
from array import array

N = 32000
x = array('f', bytes(4 * N))
for i in range(N):
    x[i] = ((i * 37) % 2001 - 1000) / 32768

HP = [
    (0.9384318012763266, -0.9384318012763266, 0.0, -0.9614814515953285, 0.0),
    (1.0, -2.0, 1.0, -1.936937343346109, 0.938431804016836),
    (1.0, -2.0, 1.0, -1.9745034942895083, 0.9760269394471773),
]
NOTCH = (0.9996728578106041, -1.9989603227048793, 0.9996728578106041,
         -1.9989603227048793, 0.9993457156212082)

@micropython.native
def biquad(v, s):
    b0, b1, b2, a1, a2 = s
    z1 = 0.0
    z2 = 0.0
    for i in range(len(v)):
        u = v[i]
        y = b0 * u + z1
        z1 = b1 * u - a1 * y + z2
        z2 = b2 * u - a2 * y
        v[i] = y

t0 = time.ticks_us()
for s in HP:
    biquad(x, s)
t1 = time.ticks_us()
for i in range(N - 1, 0, -1):
    x[i] = x[i] - 0.97 * x[i - 1]
t2 = time.ticks_us()
biquad(x, NOTCH)
biquad(x, NOTCH)
t3 = time.ticks_us()

print('highpass ms', time.ticks_diff(t1, t0) / 1000)
print('preemph  ms', time.ticks_diff(t2, t1) / 1000)
print('notch x2 ms', time.ticks_diff(t3, t2) / 1000)
print('total    ms', time.ticks_diff(t3, t0) / 1000)