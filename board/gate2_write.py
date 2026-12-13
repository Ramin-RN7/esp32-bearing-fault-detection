import model, json

REC = [('H_10_0', '10'), ('B_11_2', '11'), ('H_13_0', '13'), ('C_19_2', '19'), ('H_2_0', '02')]

def stages(m, feats):
    s = m['standardize']
    z = [(feats[i] - s['mean'][i]) / s['scale'][i] for i in range(25)]
    p = m['pca']
    c = [z[i] - p['mean'][i] for i in range(25)]
    comp = [sum(c[i] * row[i] for i in range(25)) for row in p['components']]
    n = m['mlp']
    h = []
    for j in range(10):
        a = n['hidden_bias'][j]
        for k in range(4):
            a += comp[k] * n['hidden_weights'][k][j]
        h.append(a if a > 0 else 0.0)
    o = n['output_bias']
    for j in range(10):
        w = n['output_weights'][j]
        if isinstance(w, list):
            w = w[0]
        o += h[j] * w
    return z, comp, h, model.sigmoid(o)

for name, b in REC:
    m = model.load('lobo_bearing_%s.json' % b)
    g = json.load(open(name + '.json'))
    wins = []
    mfg = []
    probs = []
    for i, w in enumerate(g['windows']):
        wid = w.get('window', i + 1)
        z, comp, h, p = stages(m, w['features'])
        probs.append(p)
        wins.append({'window': wid, 'features': w['features'], 'probability': p})
        mfg.append({'window': wid, 'standardized': z, 'pca': comp, 'hidden': h, 'probability': p})
    score = sum(probs) / len(probs)
    out = {'recording': name, 'model': 'models/lobo_bearing_%s.json' % b,
           'windows': wins, 'model_from_golden': mfg,
           'score': score, 'decision': 1 if score >= 0.5 else 0}
    f = open('out_' + name + '.json', 'w')
    json.dump(out, f)
    f.close()
    print(name, 'written', score)