import time
from array import array
import emlearn_iir

N = 32000

def x_at(i):
    return ((i * 37) % 2001 - 1000) / 32768

HP = [
    (0.9384318012763266, -0.9384318012763266, 0.0, -0.9614814515953285, 0.0),
    (1.0, -2.0, 1.0, -1.936937343346109, 0.938431804016836),
    (1.0, -2.0, 1.0, -1.9745034942895083, 0.9760269394471773),
]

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

x = array('f', bytes(4 * N))
for i in range(N):
    x[i] = x_at(i)

ref = array('f', x)
for s in HP:
    biquad(ref, s)
peak = 0.0
for i in range(N):
    if abs(ref[i]) > peak:
        peak = abs(ref[i])

def coeffs(neg):
    c = []
    for b0, b1, b2, a1, a2 in HP:
        if neg:
            a1 = -a1
            a2 = -a2
        c += [b0, b1, b2, 1.0, a1, a2]
    return array('f', c)

for neg in (False, True):
    y = array('f', x)
    f = emlearn_iir.new(coeffs(neg))
    t0 = time.ticks_us()
    f.run(y)
    t1 = time.ticks_us()
    worst = 0.0
    for i in range(N):
        d = abs(y[i] - ref[i])
        if d > worst:
            worst = d
    print('negated a' if neg else 'scipy a', 'run ms', time.ticks_diff(t1, t0) / 1000, 'worst/peak', worst / peak)