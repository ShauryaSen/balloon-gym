"""round2/table.md and loop2.png from fast3 results (results2.json, fast_report.py --json) and winds2.json.

    python table2.py results2.json winds2.json ../results.json   # last = round-1 results (a, b, limited)
Hours = fast-loop "late" (mean of the 5.1M-6.0M evaluations x 48), 2021 validation only.
"""
import json
import statistics as S
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["limited", "a", "b", "cal", "cal_size", "cal_b", "limited_early", "cal_early"]
LABEL = {"limited": "limited (ERA5 2019)", "a": "a (tuned)", "b": "b (recoloured)", "cal": "cal",
         "cal_size": "cal+size", "cal_b": "cal+b", "limited_early": "limited_early", "cal_early": "cal_early"}


def main(r2, w2, r1):
    res = {k: {int(s): v["late"] for s, v in d.items()} for k, d in json.loads(Path(r1).read_text()).items()
           if k in ("a", "b", "limited")}
    res.update({k: {int(s): v["late"] for s, v in d.items()} for k, d in json.loads(Path(r2).read_text()).items()})
    for k in list(res):
        if k not in ORDER:
            ORDER.append(k)
    w = json.loads(Path(w2).read_text())
    mean = {k: S.mean(v.values()) for k, v in res.items() if v}
    f2 = lambda x: f"{x:+.2f}"
    out = ["| Candidate | Seeds 1-4 (h) | Mean | SD | − limited | − a | Round |", "|---|---|---|---|---|---|---|"]
    for k in ORDER:
        if k not in res or not res[k]:
            continue
        h = [res[k][s] for s in sorted(res[k])]
        sd = S.stdev(h) if len(h) > 1 else float("nan")
        ref = "limited_early" if k == "cal_early" else "limited"
        dl = f2(mean[k] - mean[ref]) + (" (vs limited_early)" if ref != "limited" else "")
        out.append(f"| {LABEL.get(k, k)} | {', '.join(f'{x:.2f}' for x in h)} | {mean[k]:.2f} | {sd:.2f} | {dl} | "
                   f"{f2(mean[k] - mean['a'])} | {1 if k in ('a', 'b', 'limited') else 2} |")
    out += ["", "Wind statistics, launch band |lat| ≤ 10°, mean of Jan/Apr/Jul 2019 files; first third = 0–78 h, last "
            "third = 162–240 h (early files hold 0–90 h only). 24-h change = RMS vector change (segments.py definition, "
            "not round-1's mean |ΔV|).", "",
            "| Candidate | Opposing % first / last | u lag 1/3/5 first | u lag 1/3/5 last | v lag 1/3/5 first | "
            "v lag 1/3/5 last | 24-h change m/s first / last |", "|---|---|---|---|---|---|---|"]
    g = lambda x: "/".join(f"{y:.2f}".replace("0.", ".") for y in x)
    for k in ORDER:
        if k not in w:
            continue
        p = w[k]["pooled"]
        fi, la = p["first"], p.get("last")
        L = lambda f, d="—": f if la else d
        out.append(f"| {LABEL.get(k, k)} | {100 * fi['opp']:.1f} / {L(f'{100 * la['opp']:.1f}' if la else '')} | "
                   f"{g(fi['u'])} | {L(g(la['u']) if la else '')} | {g(fi['v'])} | {L(g(la['v']) if la else '')} | "
                   f"{fi['chg24']:.2f} / {L(f'{la['chg24']:.2f}' if la else '')} |")
    Path("table.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    names = [k for k in ORDER if res.get(k)]
    for i, k in enumerate(names):
        h = list(res[k].values())
        col = "#6e7781" if k in ("a", "b", "limited") else ("#d1661b" if "early" in k else "#2a6fdb")
        ax.scatter([i] * len(h), h, s=24, facecolors="none", edgecolors=col, linewidths=1.2, zorder=3)
        ax.scatter([i], [mean[k]], s=60, marker="_", color=col, linewidths=2.2, zorder=4)
    ax.axhline(mean["limited"], color="#6e7781", lw=0.8, ls="--", zorder=1)
    ax.axhline(mean["b"], color="#6e7781", lw=0.8, ls=":", zorder=1)
    ax.set_xticks(range(len(names)), [LABEL.get(k, k).replace(" (", "\n(") for k in names], fontsize=7)
    ax.set_ylabel("2021 validation hours within 50 km (of 48)", fontsize=8)
    ax.set_title("Fast loop round 2: one dot per seed, bar = mean (grey = round 1; dashed limited, dotted b)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color="#d0d7de", lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig("loop2.png")


if __name__ == "__main__":
    main(*sys.argv[1:4])
