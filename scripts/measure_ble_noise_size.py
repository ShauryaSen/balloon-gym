"""BLE simplex noise size: RMS per component of BLE's noise, its formula and pinned opensimplex 0.3

    uv run --no-project --with "opensimplex==0.3" --with numpy python scripts/measure_ble_noise_size.py ../balloon-learning-environment/balloon_learning_environment/env/simplex_wind_noise.py

Measured 2026-11-20: u 1.045, v 1.046 m/s (20 draws x 4000 points, +-2000 km, 5000-14000 Pa, 0-48 h)
"""
import sys, math, re, numpy as np, opensimplex
src = open(sys.argv[1]).read()
def table(name):
    block = src[src.index(name):]; block = block[:block.index("]")]
    return [tuple(map(float, m)) for m in re.findall(r"HarmonicParameters\(([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)\)", block)]
OSV = float(re.search(r"OPENSIMPLEX_VARIANCE = ([\d.]+)", src).group(1))
MAG = math.sqrt(1.02 / OSV)
rng = np.random.default_rng(0)
n = 4000
# balloon-like domain: +-2000 km, 5000-14000 Pa, 0-48 h
x, y = rng.uniform(-2000, 2000, n), rng.uniform(-2000, 2000, n)
p, t = rng.uniform(5000, 14000, n), rng.uniform(0, 48, n)
for comp in ("_U_COMPONENT_HARMONICS", "_V_COMPONENT_HARMONICS"):
    H = table(comp); vals = []
    for episode in range(20):
        total = np.zeros(n); W = sum(h[0] for h in H); W2 = sum(h[0]**2 for h in H)
        for w, xs, ys, ps, ts in H:
            gen = opensimplex.OpenSimplex(seed=int(rng.integers(0, 1634753849)))
            off = rng.uniform(-1, 1, 4)
            noise = np.array([gen.noise4d(a/xs+off[0], b/ys+off[1], c/ps+off[2], d/ts+off[3]) for a, b, c, d in zip(x, y, p, t)])
            total += MAG * noise * w
        vals.append(total / W * math.sqrt(W / W2))
    v = np.concatenate(vals)
    print(comp[1], "harmonics", len(H), "RMS m/s %.3f" % np.sqrt(np.mean(v**2)), "opensimplex", getattr(opensimplex, "__version__", "0.3?"))
