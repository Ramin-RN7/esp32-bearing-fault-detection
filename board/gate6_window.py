import struct
import gc
import emlearn_iir
from array import array
from math import sqrt
import hashlib, binascii

NAME = 'H_10_0'
K = 0
PEAK_TARGET = 0.8912509083747864
N = 32000
PAD = 9
PROBES = (0, 1, 2, 3, 4, 5, 10, 100, 1000, 8000, 16000, 24000, 31990, 31995, 31999)

HP = [
    (0.9384318012763266, -0.9384318012763266, 0.0, -0.9614814515953285, 0.0),
    (1.0, -2.0, 1.0, -1.936937343346109, 0.938431804016836),
    (1.0, -2.0, 1.0, -1.9745034942895083, 0.9760269394471773),
]
NOTCH = (0.9996728578106041, -1.9989603227048793, 0.9996728578106041,
         -1.9989603227048793, 0.9993457156212082)
ZI = 0.00032714218939589035
c = []
for b0, b1, b2, a1, a2 in HP:
    c += [b0, b1, b2, 1.0, a1, a2]
HP_C = array('f', c)
PRE_C = array('f', [1.0, -0.97, 0.0, 1.0, 0.0, 0.0])
n0, n1, n2, na1, na2 = NOTCH
NOTCH_C = array('f', [n0, n1, n2, 1.0, na1, na2])

def notch_pass(v):
    x0 = v[0]
    for i in range(len(v)):
        v[i] -= x0
    emlearn_iir.new(NOTCH_C).run(v)
    for i in range(len(v)):
        v[i] += x0 * 0.99984532095901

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

def biquad(v, s, z1, z2):
    b0, b1, b2, a1, a2 = s
    for i in range(len(v)):
        u = v[i]
        y = b0 * u + z1
        z1 = b1 * u - a1 * y + z2
        z2 = b2 * u - a2 * y
        v[i] = y

def rev(v):
    i = 0
    j = len(v) - 1
    while i < j:
        t = v[i]
        v[i] = v[j]
        v[j] = t
        i += 1
        j -= 1

def stats(tag, v):
    s = 0.0
    s2 = 0.0
    pk = 0.0
    for i in range(N):
        u = v[i]
        s += u
        s2 += u * u
        a = abs(u)
        if a > pk:
            pk = a
    vals = [pk, sqrt(s2 / N), s / N] + [v[i] for i in PROBES]
    print(tag, ' '.join([str(x) for x in vals]))

def time_features(x):
    n = len(x)
    s = 0.0
    for i in range(n):
        s += x[i]
    m = s / n
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    sx2 = 0.0
    mx = x[0]
    mn = x[0]
    ma = 0.0
    for i in range(n):
        u = x[i]
        d = u - m
        dd = d * d
        s2 += dd
        s3 += dd * d
        s4 += dd * dd
        sx2 += u * u
        if u > mx:
            mx = u
        if u < mn:
            mn = u
        a = abs(u)
        if a > ma:
            ma = a
    sad = 0.0
    ssd = 0.0
    zc = 0
    prev = x[0]
    pneg = prev < -1e-10
    for i in range(1, n):
        u = x[i]
        dl = u - prev
        sad += abs(dl)
        ssd += dl * dl
        ng = u < -1e-10
        if ng != pneg:
            zc += 1
        pneg = ng
        prev = u
    m2 = s2 / n
    m3 = s3 / n
    m4 = s4 / n
    return [m, sqrt(m2), sqrt(sx2 / n + 1e-12), ma, mx - mn,
            m3 / (m2 * sqrt(m2)), m4 / (m2 * m2) - 3,
            sad / (n - 1), ssd / (n - 1), (1 + zc) / n]

pcm = load_pcm(NAME + '_mic_16000Hz.wav')
peak = max(max(pcm), -min(pcm))
gain = min(1, PEAK_TARGET / (peak / 32768))
start = K * 16000

n = array('h', bytes(64000))
for i in range(N):
    v = (pcm[start + i] / 32768) * gain
    if v > 1:
        v = 1
    if v < -1:
        v = -1
    n[i] = int(v * 32767)

w = array('h', bytes(64000))
for i in range(N):
    x = n[i] / 32767
    if x > 1:
        x = 1
    if x < -1:
        x = -1
    w[i] = int(x * 32767)

h = hashlib.sha256()
h.update(w)
print(K + 1, binascii.hexlify(h.digest()).decode(), sum(w), min(w), max(w))

sig = array('f', bytes(4 * N))
for i in range(N):
    sig[i] = w[i] / 32768

del pcm, n, w
gc.collect()
emlearn_iir.new(HP_C).run(sig)

stats('hp', sig)

emlearn_iir.new(PRE_C).run(sig)

stats('pre', sig)

ext = array('f', bytes(4 * (N + 2 * PAD)))
for i in range(PAD):
    ext[i] = 2 * sig[0] - sig[PAD - i]
for i in range(N):
    ext[PAD + i] = sig[i]
for j in range(PAD):
    ext[PAD + N + j] = 2 * sig[N - 1] - sig[N - 2 - j]
biquad(ext, NOTCH, ZI * ext[0], ZI * ext[0])
rev(ext)
biquad(ext, NOTCH, ZI * ext[0], ZI * ext[0])
rev(ext)
for i in range(N):
    sig[i] = ext[PAD + i]
del ext
gc.collect()
stats('notch', sig)

import emlearn_fft
import gc
from math import cos, sin, pi

M = 65536
H = N // 2

fft = emlearn_fft.FFT(M)
emlearn_fft.fill(fft, M)

CR = array('f', bytes(4 * N))
CI = array('f', bytes(4 * N))
for k in range(N):
    ang = pi * ((k * k) % (2 * N)) / N
    CR[k] = cos(ang)
    CI[k] = -sin(ang)

BR = array('f', bytes(4 * M))
BI = array('f', bytes(4 * M))
for k in range(N):
    BR[k] = CR[k]
    BI[k] = -CI[k]
for k in range(1, N):
    BR[M - k] = CR[k]
    BI[M - k] = -CI[k]
fft.run(BR, BI)

print('free', gc.mem_free())
AR = array('f', bytes(4 * M))
AI = array('f', bytes(4 * M))

def spectrum_mag(x):
    for k in range(N):
        AR[k] = x[k] * CR[k]
        AI[k] = x[k] * CI[k]
    for k in range(N, M):
        AR[k] = 0.0
        AI[k] = 0.0
    fft.run(AR, AI)
    for k in range(M):
        r = AR[k] * BR[k] - AI[k] * BI[k]
        i = AR[k] * BI[k] + AI[k] * BR[k]
        AR[k] = r
        AI[k] = -i
    fft.run(AR, AI)
    mag = array('f', bytes(4 * (H + 1)))
    for k in range(H + 1):
        cr = AR[k] / M
        ci = -AI[k] / M
        xr = CR[k] * cr - CI[k] * ci
        xi = CR[k] * ci + CI[k] * cr
        mag[k] = sqrt(xr * xr + xi * xi)
    return mag

def freq_features(mag):
    n2 = len(mag)
    tot = 0.0
    ms = 0.0
    for k in range(n2):
        tot += mag[k] * mag[k]
        ms += mag[k]
    tot += 1e-12
    out = []
    for lo, hi in ((0, 250), (250, 500), (500, 1000), (1000, 2000),
                   (2000, 3000), (3000, 4000), (4000, 6000), (6000, 8000)):
        s = 0.0
        for k in range(2 * lo, 2 * hi):
            s += mag[k] * mag[k]
        out.append(s / tot)
    msum = ms + 1e-12
    a = 0.0
    for k in range(n2):
        a += 0.5 * k * (mag[k] + 1e-12)
    centroid = a / msum
    b = 0.0
    for k in range(n2):
        d = 0.5 * k - centroid
        b += d * d * (mag[k] + 1e-12)
    bandwidth = sqrt(b / msum)
    mm = ms / n2
    sl = 0.0
    for k in range(n2):
        sl += (k - 8000) * (mag[k] - mm)
    den = 2.0 * (8000 * 8001 * 16001 // 6)
    return out + [centroid, bandwidth, sl / den]

from math import log, exp

NF = 2048
fft2 = emlearn_fft.FFT(NF)
emlearn_fft.fill(fft2, NF)

HANN = array('f', bytes(4 * NF))
for n in range(NF):
    HANN[n] = 0.5 - 0.5 * cos(2 * pi * n / NF)

FR = array('f', bytes(4 * NF))
FI = array('f', bytes(4 * NF))
SP = array('f', bytes(4 * 1025))

def stft_features(x):
    rs = 0.0
    fl = 0.0
    for f in range(63):
        st = 512 * f - 1024
        for n in range(NF):
            j = st + n
            if j < 0 or j >= N:
                FR[n] = 0.0
            else:
                FR[n] = HANN[n] * x[j]
            FI[n] = 0.0
        fft2.run(FR, FI)
        tot = 0.0
        for k in range(1025):
            s = sqrt(FR[k] * FR[k] + FI[k] * FI[k])
            SP[k] = s
            tot += s
        thr = 0.85 * tot
        cum = 0.0
        first = 0
        for k in range(1025):
            cum += SP[k]
            if cum >= thr:
                first = k
                break
        rs += first * 7.8125
        lg = 0.0
        pw = 0.0
        for k in range(1025):
            p = SP[k] * SP[k]
            if p < 1e-10:
                p = 1e-10
            lg += log(p)
            pw += p
        fl += exp(lg / 1025) / (pw / 1025)
    return rs / 63, fl / 63

def autocorr_features(x, m):
    for k in range(N):
        AR[k] = x[k] - m
        AI[k] = 0.0
    for k in range(N, M):
        AR[k] = 0.0
        AI[k] = 0.0
    yy = 0.0
    for k in range(N):
        yy += AR[k] * AR[k]
    fft.run(AR, AI)
    for k in range(M):
        AR[k] = AR[k] * AR[k] + AI[k] * AI[k]
        AI[k] = 0.0
    fft.run(AR, AI)
    best = AR[1]
    lag = 1
    for j in range(2, 201):
        if AR[j] > best:
            best = AR[j]
            lag = j
    return best / M / (yy + 1e-12), lag

gc.collect()
t = time_features(sig)
mag = spectrum_mag(sig)
fr = freq_features(mag)
ro, fl = stft_features(sig)
ap, al = autocorr_features(sig, t[0])
nan = float('nan')
allf = t + fr[:8] + [fr[8], fr[9], ro, fl, fr[10], ap, al]
print('feat', ' '.join([str(x) for x in allf]))

import model
m = model.load('lobo_bearing_%02d.json' % int(NAME.split('_')[1]))
print('prob', model.window_prob(m, allf))
