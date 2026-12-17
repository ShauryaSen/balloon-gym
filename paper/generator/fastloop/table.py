"""Variant table: pooled launch-band column statistics (colstats.json) and fast-loop hours (results.json).

    python table.py results.json colstats.json sets/ > table.md
"""
import json
import statistics
import sys
from pathlib import Path


def pooled(st, files):
    r = [st[f] for f in files]
    s = lambda k: sum(x[k] for x in r)
    return {"opp": 100 * s("opp_n") / s("opp_den"), "urev": 100 * s("urev_n") / s("w"), "vrev": 100 * s("vrev_n") / s("w"),
            "shear": s("shear_n") / (17 * s("w")), "chg24": s("chg24_n") / (18 * s("w24"))}


def main(results, colstats, sets):
    res, st = json.loads(Path(results).read_text()), json.loads(Path(colstats).read_text())
    print("| Variant | Opposing % | u rev. % | v rev. % | Adjacent-level change m/s | 24-h change m/s | Hours 6M late, mean | Seeds |")
    print("|---|---|---|---|---|---|---|---|")
    for name, seeds in res.items():
        c = pooled(st, Path(sets, f"{name}.txt").read_text().split())
        h = [r["late"] for _, r in sorted(seeds.items())]
        hs = f"{statistics.mean(h):.2f}" if h else "running"
        print(f"| {name} | {c['opp']:.1f} | {c['urev']:.1f} | {c['vrev']:.1f} | {c['shear']:.2f} | {c['chg24']:.2f} | {hs} | "
              + ", ".join(f"{x:.2f}" for x in h) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:4])
