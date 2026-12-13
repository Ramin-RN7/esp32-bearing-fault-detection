import json, math

def load(path):
    with open(path) as f:
        return json.load(f)

def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)

def window_prob(m, feats):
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
    return sigmoid(o)