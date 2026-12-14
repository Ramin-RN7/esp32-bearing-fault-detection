import time, gc
from array import array
from math import sin, cos, pi

N = 65536
KBIN = 5

def x_at(i):
    return ((i * 37) % 2001 - 1000) / 32768

gc.collect()
print('free before', gc.mem_free())

t0 = time.ticks_ms()
re = array('f', bytes(4 * N))
im = array('f', bytes(4 * N))
cs = array('f', bytes(2 * N))
sn = array('f', bytes(2 * N))
for i in range(N // 2):
    a = -2 * pi * i / N
    cs[i] = cos(a)
    sn[i] = sin(a)
for i in range(N):
    re[i] = x_at(i)
t1 = time.ticks_ms()
print('free after alloc', gc.mem_free())
print('setup ms', time.ticks_diff(t1, t0))

j = 0
for i in range(1, N):
    bit = N >> 1
    while j & bit:
        j ^= bit
        bit >>= 1
    j ^= bit
    if i < j:
        re[i], re[j] = re[j], re[i]
        im[i], im[j] = im[j], im[i]
t2 = time.ticks_ms()
print('bit reversal ms', time.ticks_diff(t2, t1))

size = 2
while size <= N:
    half = size >> 1
    step = N // size
    for start in range(0, N, size):
        k = 0
        for m in range(start, start + half):
            wr = cs[k]
            wi = sn[k]
            p = m + half
            tr = re[p] * wr - im[p] * wi
            ti = re[p] * wi + im[p] * wr
            re[p] = re[m] - tr
            im[p] = im[m] - ti
            re[m] += tr
            im[m] += ti
            k += step
    size <<= 1
t3 = time.ticks_ms()
print('butterflies ms', time.ticks_diff(t3, t2))
print('fft total ms', time.ticks_diff(t3, t1))

sr = 0.0
si = 0.0
for n in range(N):
    ang = -2 * pi * ((KBIN * n) % N) / N
    x = x_at(n)
    sr += x * cos(ang)
    si += x * sin(ang)
print('fft  bin', KBIN, re[KBIN], im[KBIN])
print('direct bin', KBIN, sr, si)
print('free end', gc.mem_free())