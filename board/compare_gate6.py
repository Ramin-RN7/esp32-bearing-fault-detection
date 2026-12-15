import json, sys
name = sys.argv[1]
k = int(sys.argv[2])
g = json.load(open('reference/a5/golden/%s.json' % name))
c = json.load(open('reference/a5/contract.json'))
w = g['windows'][k - 1]
names = c['features']['names']
spread = c['features']['spread']
tol = c['tolerances']['feature_fraction_of_spread']
rows = [l.split() for l in sys.stdin.read().splitlines()]
row = [r for r in rows if r and r[0] == 'feat']
if not row:
    print('feat MISSING')
    print('FAIL')
    sys.exit()
v = [float(x) for x in row[0][1:]]
bad = False
worst_all = 0.0
checked = 0
for i, a in enumerate(v):
    if a != a:
        continue
    checked += 1
    ref = w['features'][i]
    diff = abs(a - ref)
    if tol[names[i]] == 0:
        frac = 0.0 if diff == 0 else 99.0
        if diff != 0 and w['lag_gap'] < c['tolerances']['lag_near_tie']:
            frac = 0.0
            print('(near tie: lag_gap %.4f, a different lag is allowed)' % w['lag_gap'])
    else:
        frac = diff / (tol[names[i]] * spread[i])
    ok = frac <= 1
    bad = bad or not ok
    worst_all = max(worst_all, frac)
    print('%-20s %-14.8g ref %-14.8g fraction %.3f %s' % (names[i], a, ref, frac, 'OK' if ok else 'FAIL'))
print('features checked:', checked, 'worst fraction %.3f' % worst_all)
prow = [r for r in rows if r and r[0] == 'prob']
if not prow:
    print('prob MISSING')
    bad = True
else:
    pb = float(prow[0][1])
    pref = w['probability']
    ptol = c['tolerances']['probability']['window']
    pfrac = abs(pb - pref) / ptol
    print('probability %.6f ref %.6f fraction %.3f %s' % (pb, pref, pfrac, 'OK' if pfrac <= 1 else 'FAIL'))
    bad = bad or pfrac > 1
print('FAIL' if bad else 'PASS')
