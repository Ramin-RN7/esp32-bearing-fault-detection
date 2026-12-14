import struct
from array import array

NAME = 'H_2_0'
PEAK_TARGET = 0.8912509083747864

def load_pcm(path):
    with open(path, 'rb') as f:
        d = f.read()
    i = 12
    while i < len(d) - 8:
        cid = d[i:i+4]
        size = struct.unpack('<I', d[i+4:i+8])[0]
        if cid == b'data':
            return array('h', d[i+8:i+8+size])
        i += 8 + size + (size & 1)
    raise ValueError('no data chunk')

pcm = load_pcm(NAME + '_mic_16000Hz.wav')
peak = max(max(pcm), -min(pcm))
gain = min(1, PEAK_TARGET / (peak / 32768))
print(len(pcm), peak, gain)

import hashlib, binascii

n = array('h', bytes(2 * len(pcm)))
for i in range(len(pcm)):
    v = (pcm[i] / 32768) * gain
    if v > 1:
        v = 1
    if v < -1:
        v = -1
    n[i] = int(v * 32767)

h = hashlib.sha256()
h.update(n)
print(binascii.hexlify(h.digest()).decode())

def make_window(n, start):
    w = array('h', bytes(64000))
    for i in range(32000):
        x = n[start + i] / 32767
        if x > 1:
            x = 1
        if x < -1:
            x = -1
        w[i] = int(x * 32767)
    return w

import gc

for k in range(9):
    w = make_window(n, k * 16000)
    h = hashlib.sha256()
    h.update(w)
    print(k + 1, binascii.hexlify(h.digest()).decode(), sum(w), min(w), max(w))
    gc.collect()