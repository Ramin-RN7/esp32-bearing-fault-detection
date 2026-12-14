import json, sys
name = sys.argv[1]
g = json.load(open('reference/a5/golden/%s.json' % name))
lines = [l.split() for l in sys.stdin.read().splitlines()]
rows = [l for l in lines if len(l) == 5 and l[0].isdigit()]
norm = [l[0] for l in lines if len(l) == 1 and len(l[0]) == 64]
head = [l for l in lines if len(l) == 3]
bad = 0
for i, w in enumerate(g['windows']):
    p = w['pcm']
    exp = [str(i + 1), p['sha256'], str(p['sum']), str(p['min']), str(p['max'])]
    ok = i < len(rows) and rows[i] == exp
    bad += not ok
    print(i + 1, 'OK' if ok else 'MISMATCH')
ok_n = bool(norm) and norm[0] == g['normalized_sha256']
ok_g = bool(head) and abs(float(head[0][2]) - g['gain']) < 1e-6
print('normalized hash', 'OK' if ok_n else 'MISMATCH')
print('gain', 'OK' if ok_g else 'MISMATCH', head[0][2] if head else '-', g['gain'])
print('PASS' if bad == 0 and ok_n and ok_g else 'FAIL')