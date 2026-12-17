"""Matched forecast error, five training sources: table and figure.

On Unicorn (stdlib only), gather the evidence into one JSON:
    python3 matched.py collect --matched1 ~/balloongym-transfer/matched1 --matched2 ~/balloongym-transfer/matched2 \
        --build /share/dean/sps252/balloongym-transfer/matched2/records/manifest.json > matched.json
Here, write matched.md and matched.png from it:
    python matched.py render matched.json

Hours = TWR50 x 48. 2021: the best validation TWR50 on the 128 ERA5 2021 launches (the checkpoint that is scored).
2022: sum of ticks within 50 km / sum of ticks over the 384 ERA5 2022 launches, x 48. Mean and sample SD over seeds.
Verdict rule (EXPERIMENTS.md, matched2): A beats B on 2022 only if mean(A) - mean(B) > max(SD(A), SD(B)).
"""

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

ARMS = ["ble", "cbottle_calibrated", "cbottle_original", "gp_fitted", "era5"]
LABEL = {"ble": "BLE generator", "cbottle_calibrated": "cBottle calibrated (ours)", "cbottle_original": "cBottle original",
         "gp_fitted": "Fitted random wind", "era5": "ERA5 2019 (reference)"}
SEEDS = [1, 2, 3, 4, 5]
SHORT = {"ble": "BLE", "cbottle_calibrated": "calibrated", "cbottle_original": "original", "gp_fitted": "random wind", "era5": "ERA5"}


def collect(a):
    out = {"seeds": {}, "test": {}, "drift": {}, "build": {}}
    for snap, rows in ((a.matched1, "scores/matched.jsonl"), (a.matched2, "scores/matched2.jsonl")):
        for path in sorted(glob.glob(f"{snap}/runs/full-*/trained.json")):
            t = json.load(open(path))
            arm = t["source"].removesuffix("_matched")
            key = f"{arm}-s{t['seed']}"
            assert key not in out["seeds"], f"two completed runs for {key}"
            out["seeds"][key] = {**t, "run": str(Path(path).parent.name)}
        drift = {}
        for line in open(f"{snap}/{rows}"):
            r = json.loads(line)
            name = r["policy"]
            cell = (drift if name == "coast" else out["test"].setdefault(name, {})).setdefault(r["month"] if "month" in r else "all", [0, 0, 0])
            cell[0] += r["ticks"]; cell[1] += r["n_moves"]; cell[2] += 1
        out["drift"][Path(rows).name] = drift
    m = json.load(open(a.build))
    out["build"] = {"error_sha256": m["error_sha256"], "data_sha256": m["data_sha256"],
                    "matched1_arrays_equal": m["matched1_arrays_equal"], "checks": m["checks"]}
    json.dump(out, sys.stdout, indent=1)


def stats(xs):
    return statistics.mean(xs), statistics.stdev(xs)


def hours(cells):
    return 48 * sum(c[0] for c in cells.values()) / sum(c[1] for c in cells.values())


def render(a):
    d = json.load(open(a.data))
    here = Path(a.data).resolve().parent
    v21 = {arm: [48 * d["seeds"][f"{arm}-s{s}"]["best_twr50"] for s in SEEDS] for arm in ARMS}
    v22 = {}
    for arm in ARMS:
        v22[arm] = []
        for s in SEEDS:
            cells = d["test"][f"{arm}_matched-s{s}"]
            assert sum(c[2] for c in cells.values()) == 384
            v22[arm].append(hours(cells))
    drifts = [hours(c) for c in d["drift"].values()]
    assert len(set(round(x, 9) for x in drifts)) == 1, f"drift differs between scoring jobs: {drifts}"
    drift = drifts[0]

    lines = ["# Matched forecast error: five training sources", "",
             "Measured. Station keeping, hours within 50 km per 48 h flight (TWR50 × 48). Each source: 324 local patches "
             "(21 × 21 nodes over ±500 km, 18 levels, 6 h, 48 h) with the same stored forecast error; generated and ERA5 "
             "patches share window index, start frame and centre per patch (BLE has no dates). Setup C QR-DQN, 40M "
             "transitions, seeds 1–5. 2021: best validation checkpoint on 128 ERA5 2021 launches (the checkpoint scored; "
             "biased upward). 2022: that checkpoint on 384 ERA5 2022 launches, σ 3.2 m/s, scored once. Rule and design: "
             "`paper/EXPERIMENTS.md` (matched2), `v2/MATCHED.md`. Built by `matched.py` from `matched.json`.", "",
             "| Training source | Year | s1 | s2 | s3 | s4 | s5 | Mean | SD |", "|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for year, v in (("2021 val", v21[arm]), ("2022 test", v22[arm])):
            m, sd = stats(v)
            lines.append(f"| {LABEL[arm]} | {year} | " + " | ".join(f"{x:.2f}" for x in v) + f" | **{m:.2f}** | {sd:.2f} |")
    lines.append(f"| Drift (no control) | 2022 test | | | | | | {drift:.2f} | |")

    lines += ["", "## Build checks (measured, from the matched2 build; BLE and ERA5 arrays bit-identical to matched1)", "",
              "| Training source | Mean speed, m/s | Level-to-level diff. RMS, m/s | 6 h change RMS, m/s | Holding altitude exits box | Box exits in training (mean of 5 seeds) | Exits / episode ends |",
              "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        c = d["build"]["checks"][arm]
        runs = [d["seeds"][f"{arm}-s{s}"] for s in SEEDS]
        ex = statistics.mean(r["box_exits"] for r in runs)
        ends = statistics.mean(r["episode_ends"] for r in runs)
        lines.append(f"| {LABEL[arm]} | {c['mean_speed_ms']:.2f} | {c['level_difference_rms_ms']:.2f} | {c['change_6h_rms_ms']:.2f} | "
                     f"{100 * c['coast_box_exit_fraction']:.0f}% | {ex:,.0f} | {ex / ends:.2f} |")
    e = d["build"]["checks"]["error"]
    lines += ["", f"Shared forecast error: {e['rms_ms']:.3f} m/s RMS per component, hash `{d['build']['error_sha256'][:8]}…` (matched1's)."]

    # verdict
    def verdict(x, y):
        (mx, sx), (my, sy) = stats(v22[x]), stats(v22[y])
        diff, bar = mx - my, max(sx, sy)
        word = "beats" if diff > bar else ("is beaten by" if -diff > bar else "is comparable to")
        return diff, bar, word

    diff, bar, word = verdict("cbottle_calibrated", "ble")
    de, be, we = verdict("cbottle_calibrated", "era5")
    db, bb, wb = verdict("ble", "era5")
    dg, bg, wg = verdict("cbottle_calibrated", "gp_fitted")
    m = {arm: stats(v22[arm])[0] for arm in ARMS}
    lines += ["", "## Verdict (pre-written rule: beats only if the 2022 mean difference exceeds the larger seed SD)", "",
              f"1. cBottle calibrated {word} BLE on 2022: {m['cbottle_calibrated']:.2f} vs {m['ble']:.2f} h, {diff:+.2f} h against a threshold of {bar:.2f} h.",
              f"2. Reference: BLE {wb} ERA5 ({db:+.2f}, threshold {bb:.2f}); cBottle calibrated {we} ERA5 ({de:+.2f}, threshold {be:.2f}).",
              f"3. cBottle calibrated {wg} fitted random wind ({dg:+.2f}, threshold {bg:.2f}); cBottle original is far below all ({m['cbottle_original']:.2f} h).",
              "4. Order by mean, 2021: " + " > ".join(SHORT[a] for a in sorted(ARMS, key=lambda a: -stats(v21[a])[0]))
              + "; 2022: " + " > ".join(SHORT[a] for a in sorted(ARMS, key=lambda a: -m[a]))
              + ". Training box exits differ by source (table above), so a gap is not wind realism alone.",
              ]
    (here / "matched.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    colors = {"ble": "#c0392b", "cbottle_calibrated": "#1f6fb2", "cbottle_original": "#7fa7cf", "gp_fitted": "#8e8e8e", "era5": "#2b2b2b"}
    for i, arm in enumerate(ARMS):
        for j, (v, filled) in enumerate(((v21[arm], False), (v22[arm], True))):
            x = [i + (j - 0.5) * 0.36 + (k - 2) * 0.045 for k in range(5)]
            ax.scatter(x, v, s=22, facecolors=colors[arm] if filled else "none", edgecolors=colors[arm], linewidths=1.1, zorder=3)
            m = statistics.mean(v)
            ax.plot([x[0] - 0.04, x[-1] + 0.04], [m, m], color=colors[arm], lw=1.4, zorder=2)
    ax.axhline(drift, color="#999999", lw=0.8, ls="--")
    ax.text(len(ARMS) - 0.55, drift + 0.15, f"drift, 2022: {drift:.2f} h", ha="right", va="bottom", fontsize=7, color="#666666")
    ax.set_xticks(range(len(ARMS)), [LABEL[a].replace(" (", "\n(") for a in ARMS], fontsize=7.5)
    ax.set_ylabel("Hours within 50 km (of 48)", fontsize=8)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.scatter([], [], s=22, facecolors="none", edgecolors="#444", label="2021 validation (best checkpoint)")
    ax.scatter([], [], s=22, facecolors="#444", edgecolors="#444", label="2022 test")
    ax.legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0, 0.1))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Matched forecast error: one dot per seed, line = 5-seed mean", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(here / "matched.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--matched1", required=True)
    c.add_argument("--matched2", required=True)
    c.add_argument("--build", required=True)
    r = sub.add_parser("render")
    r.add_argument("data")
    a = p.parse_args()
    collect(a) if a.command == "collect" else render(a)
