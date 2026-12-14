import json, sys
name = sys.argv[1]
k = int(sys.argv[2])
g = json.load(open('reference/a5/golden/%s.json' % name))
w = g['windows'][k - 1]
tol = json.load(open('reference/a5/contract.json'))['tolerances']['signal_fraction_of_peak']
lines = [l.split() for l in sys.stdin.read().splitlines()]
win = [l for l in lines if len(l) == 5 and l[0].isdigit()]
p = w['pcm']
exp = [str(k), p['sha256'], str(p['sum']), str(p['min']), str(p['max'])]
ok = bool(win) and win[0] == exp
print('pcm window', 'OK' if ok else 'MISMATCH')
bad = not ok
for tag, key in (('hp', 'highpass'), ('pre', 'preemphasis'), ('notch', 'notch')):
    row = [l for l in lines if l and l[0] == tag]
    if not row:
        print(key, 'MISSING')
        bad = True
        continue
    v = [float(x) for x in row[0][1:]]
    ref = w[key]
    r = [ref['peak'], ref['rms'], ref['mean']] + ref['probes']
    if len(v) != len(r):
        print(key, 'WRONG LENGTH', len(v), len(r))
        bad = True
        continue
    worst = max(abs(a - b) for a, b in zip(v, r))
    frac = worst / (tol[key] * ref['peak'])
    print(key, 'fraction of tolerance %.3f' % frac, 'OK' if frac <= 1 else 'FAIL')
    bad = bad or frac > 1
print('FAIL' if bad else 'PASS')