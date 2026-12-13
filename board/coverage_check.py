import json, glob
want = {'H_10_0': '10', 'B_11_2': '11', 'H_13_0': '13', 'C_19_2': '19', 'H_2_0': '02'}
total = 0
for fn in sorted(glob.glob('board/gate2_out/out_*.json')):
    d = json.load(open(fn))
    ids = sorted(w['window'] for w in d['model_from_golden'])
    model_ok = d['model'] == 'models/lobo_bearing_%s.json' % want[d['recording']]
    total += len(ids)
    print(d['recording'], 'windows', ids == list(range(1, 10)), 'fold model ok', model_ok)
print('model_from_golden windows in total:', total, 'of 45')
