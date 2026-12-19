"""Tables and figure for targetdistance1 (targeted observation by distance).

    python distance_build.py geometry --out .                       # slot counts per band; needs no scores
    python distance_build.py analyse --rows rows.jsonl --out .      # results.json, results.md, by_distance.{png,pdf}

Rows: see distance_analysis.load_rows. Run from this directory (plain NumPy and Matplotlib; no JAX needed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import distance_analysis as A
import distance_geometry as G

BLE, CAL, DRIFT, STEER = "#c0392b", "#1f6fb2", "#8e8e8e", "#2b8a3e"
LABEL = {"ble": "BLE", "cbottle_calibrated": "calibrated cBottle", "drift": "drift", "steer": "steer"}


def _fmt_ci(ci, nd=1):
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def geometry_markdown(geo: dict) -> str:
    c, fw = G.counts(geo), G.first_window_counts(geo)
    t = ["# Targeted observation by distance: slot counts on the fleet3 test launches (computed from geometry, no scores)", "",
         f"{c['launches']} launches (seeds 0 to {c['launches'] - 1}; month m has seeds 32(m-1)..32m-1), {c['sites_per_launch']} sites each, "
         f"{c['windows_per_site']} open windows per site = {c['total_slots']:,} slots. Distance = great-circle km from a site's centre to the nearest of the four "
         f"initial balloon positions. Geometry replayed from `balloongym.missions.draw` in NumPy (`distance_geometry.py`; checked equal to v2's source on all 384 launches by `test_by_distance.py`).", "",
         "| band | sites | share of sites | slots | first-window slots | later-window slots |", "|---|---|---|---|---|---|"]
    for b, name in enumerate(G.BANDS):
        t.append(f"| {name} km | {c['sites'][b]:,} | {100 * c['sites'][b] / c['total_sites']:.1f}% | {c['slots'][b]:,} | {fw['first'][b]:,} | {fw['later'][b]:,} |")
    t += ["", "Sites per month, bands in the order above:", "", "| month | " + " | ".join(G.SHORT) + " |", "|---|---|---|---|---|"]
    t += [f"| {m} | " + " | ".join(map(str, v)) + " |" for m, v in c["sites_per_month"].items()]
    d = c["distance_km"]
    t += ["", f"Distance: min {d['min']:.1f} km, max {d['max']:.1f} km, 5/25/50/75/95th percentile {d['quantiles_5_25_50_75_95']} km. "
              "Sites within 10 km of an edge (sensitive to edge handling): " + ", ".join(f"{e} km: {v['within_10km']}" for e, v in c["sites_near_edges"].items()) + "."]
    return "\n".join(t) + "\n"


def results_markdown(r: dict, synthetic: bool) -> str:
    head = ["# Targeted observation by distance (targetdistance1)", ""]
    if synthetic:
        head += ["**SYNTHETIC INPUT. These numbers are test fixtures, not results.**", ""]
    a, S = r["all_windows"], r["all_windows"]["seeds"]
    t = head + [f"Slots seen / slots, rate, per band. Learned arms: mean over {S} paired training seeds. Gaps are calibrated minus BLE in percentage points, "
                f"95% interval resampling whole months and seed pairs together ({r['n_boot']:,} draws, seed {r['boot_seed']}).", "",
                "## Rates by band (all windows)", "", "| arm | " + " | ".join(G.BANDS) + " | overall |", "|---|---|---|---|---|---|"]
    for arm in (*A.LEARNED, *A.REFERENCES):
        if arm not in a["rates"]:
            continue
        seen, rate = np.asarray(a["rates"][arm]["seen"], float), np.asarray(a["rates"][arm]["rate"], float)
        if seen.ndim == 2:
            seen, rate = seen.mean(0), rate.mean(0)
        cells = [f"{s:,.0f}/{d:,} = {100 * x:.1f}%" for s, d, x in zip(seen, a["slots"], rate)]
        t.append(f"| {LABEL[arm]} | " + " | ".join(cells) + f" | {100 * r['overall'][arm]['mean']:.2f}% |")
    t += ["", "## Gaps (calibrated minus BLE, pp)", "", "| window set | slots (inside / near / middle / far) | [0,50) | near | middle | far | **far minus near (primary)** | far gap supported? |",
          "|---|---|---|---|---|---|---|---|"]
    for key, name in (("all_windows", "all"), ("first_window", "first window"), ("later_windows", "later windows")):
        c = r[key]
        gaps = [f"{c['gap_pp'][n]['mean']:+.1f} {_fmt_ci(c['gap_pp'][n]['ci95'])}" for n in G.SHORT]
        t.append(f"| {name} | {' / '.join(f'{x:,}' for x in c['slots'])} | " + " | ".join(gaps)
                 + f" | **{c['primary']['mean_pp']:+.1f}** {_fmt_ci(c['primary']['ci95_pp'])} | {'yes' if c['far_gap_supported'] else 'no'} |")
    t += ["", "Far gap supported = the 95% interval of the far gap lies above zero (the ledger's condition for claiming a far-site advantage). A positive primary with an "
          "unsupported far gap can be catching up at near sites.", "", "## Per seed (all windows, pp)", "", "| seed pair | far gap | near gap | far minus near |", "|---|---|---|---|"]
    for k, (f, n, p) in enumerate(zip(a["far_gap"]["seed_pp"], a["near_gap"]["seed_pp"], a["primary"]["seed_pp"]), 1):
        t.append(f"| {k} | {f:+.1f} | {n:+.1f} | {p:+.1f} |")
    o = r["overall"]
    t += ["", f"Original overall score (visit_fraction): BLE {100 * o['ble']['mean']:.2f}%, calibrated {100 * o['cbottle_calibrated']['mean']:.2f}%, difference {o['calibrated_minus_ble_pp']:+.2f} pp.",
          "", "## Sensitivity", "", "Edge handling: one edge moved by 10 km, all windows (2,000 draws).", "",
          "| edge | shift | slots (inside / near / middle / far) | primary pp | far gap pp |", "|---|---|---|---|---|"]
    for s in r["edge_sensitivity"]:
        t.append(f"| {s['edge_km']} km | {s['shift_km']:+.0f} | {' / '.join(f'{x:,}' for x in s['slots'])} | {s['primary_pp']:+.1f} {_fmt_ci(s['primary_ci95'])} | "
                 f"{s['far_gap_pp']:+.1f} {_fmt_ci(s['far_gap_ci95'])} |")
    lo = r["leave_one_month_out"]
    pr = [x["primary_pp"] for x in lo]
    t += ["", f"Leaving out one month at a time: primary ranges {min(pr):+.1f} to {max(pr):+.1f} pp (full {a['primary']['mean_pp']:+.1f}); far gap ranges "
              f"{min(x['far_gap_pp'] for x in lo):+.1f} to {max(x['far_gap_pp'] for x in lo):+.1f}.", ""]
    if r["sparse_cells"]:
        t += [f"Sparse hits (fewer than {A.SPARSE_HITS} slots seen): " + "; ".join(f"{x['arm']} seed index {x['seed_index']} {x['band']} ({x['seen']})" for x in r["sparse_cells"]) + "."]
    else:
        t += [f"No arm, seed and band has fewer than {A.SPARSE_HITS} slots seen."]
    if a["boot_draws_with_empty_band"]:
        t += [f"{a['boot_draws_with_empty_band']} bootstrap draws had an empty band; those are left out of the interval."]
    return "\n".join(t) + "\n"


def figure(r: dict, path_stem: Path, synthetic: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = r["all_windows"]
    fig, ax = plt.subplots(2, 2, figsize=(9.2, 6.6), dpi=200, constrained_layout=True)
    x = np.arange(4)
    # (a) rates by band
    A_ = ax[0, 0]
    for arm, color, dx in (("ble", BLE, -0.12), ("cbottle_calibrated", CAL, 0.12)):
        seen, rate = np.asarray(a["rates"][arm]["seen"], float), np.asarray(a["rates"][arm]["rate"], float)
        for k in range(rate.shape[0]):
            A_.scatter(x + dx + (k - (rate.shape[0] - 1) / 2) * 0.025, 100 * rate[k], s=10, color=color, alpha=0.7, zorder=3)
        A_.plot(x + dx, 100 * rate.mean(0), "_", color=color, ms=14, mew=2, zorder=4, label=LABEL[arm])
    for arm, color in (("drift", DRIFT), ("steer", STEER)):
        if arm in a["rates"]:
            A_.plot(x, 100 * np.asarray(a["rates"][arm]["rate"]), "--", color=color, lw=1, marker="o", ms=3, label=LABEL[arm], zorder=2)
    A_.set_xticks(x, [n.replace(" ", "\n") + "\nkm" for n in G.BANDS], fontsize=7)
    A_.set_ylabel("slots seen (%)", fontsize=8)
    A_.set_title("(a) Rate by starting distance", fontsize=9, loc="left")
    A_.legend(fontsize=7, frameon=False)
    # (b) gap by band, all / first / later windows
    B = ax[0, 1]
    for key, label, color, dx in (("all_windows", "all windows", "#222222", 0.0), ("first_window", "first window", "#e08e0b", -0.2), ("later_windows", "later windows", "#6a4c93", 0.2)):
        g = r[key]["gap_pp"]
        m = np.array([g[n]["mean"] for n in G.SHORT])
        lo, hi = np.array([g[n]["ci95"] for n in G.SHORT]).T
        B.errorbar(x + dx, m, [m - lo, hi - m], fmt="o", ms=4, capsize=2, color=color, label=label, lw=1)
    B.axhline(0, color="#999", lw=0.8)
    B.set_xticks(x, [n.replace(" ", "\n") + "\nkm" for n in G.BANDS], fontsize=7)
    B.set_ylabel("calibrated minus BLE (pp)", fontsize=8)
    B.set_title("(b) Gap by band, 95% interval", fontsize=9, loc="left")
    B.legend(fontsize=7, frameon=False)
    # (c) primary, far gap, near gap, per seed and overall
    C = ax[1, 0]
    for i, (name, label) in enumerate((("far_gap", "far gap"), ("near_gap", "near gap"), ("primary", "far minus near\n(primary)"))):
        v = a[name]
        seeds = np.asarray(v["seed_pp"])
        C.scatter(np.full(seeds.size, i) + np.linspace(-0.12, 0.12, seeds.size), seeds, s=12, color="#777", zorder=3)
        C.errorbar([i], [v["mean_pp"]], [[v["mean_pp"] - v["ci95_pp"][0]], [v["ci95_pp"][1] - v["mean_pp"]]], fmt="D", color=CAL, capsize=3, ms=5, zorder=4)
    C.axhline(0, color="#999", lw=0.8)
    C.set_xticks(range(3), ["far gap", "near gap", "far minus near\n(primary)"], fontsize=7.5)
    C.set_ylabel("percentage points", fontsize=8)
    C.set_title("(c) Seeds (grey) and 95% interval (diamond)", fontsize=9, loc="left")
    # (d) slots per band
    D = ax[1, 1]
    D.bar(x, a["slots"], color="#bbbbbb")
    for i, n in enumerate(a["slots"]):
        D.text(i, n, f"{n:,}", ha="center", va="bottom", fontsize=7)
    D.set_xticks(x, [n.replace(" ", "\n") + "\nkm" for n in G.BANDS], fontsize=7)
    D.set_ylabel("slots (site x open window)", fontsize=8)
    D.set_title("(d) What each band rests on", fontsize=9, loc="left")
    for axis in ax.ravel():
        axis.tick_params(axis="y", labelsize=7)
        for s in ("top", "right"):
            axis.spines[s].set_visible(False)
    if synthetic:
        fig.suptitle("SYNTHETIC INPUT: test fixture, not results", color="#c0392b", fontsize=11, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}")
    plt.close(fig)


def build(rows, out: Path, n_boot: int = A.N_BOOT, synthetic: bool = False, source: str = "") -> dict:
    geo = G.test_launches()
    scores = A.load_rows(rows, geo, source)
    r = A.analyse(scores, geo, n_boot)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(r, indent=1))
    (out / "results.md").write_text(results_markdown(r, synthetic))
    figure(r, out / "by_distance", synthetic)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("geometry")
    g.add_argument("--out", type=Path, default=Path(__file__).parent)
    a = sub.add_parser("analyse")
    a.add_argument("--rows", required=True, help="JSONL of flights (distance_analysis.load_rows)")
    a.add_argument("--out", type=Path, default=Path(__file__).parent)
    a.add_argument("--n-boot", type=int, default=A.N_BOOT)
    args = p.parse_args(argv)
    if args.cmd == "geometry":
        geo = G.test_launches()
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "geometry.json").write_text(json.dumps({**G.counts(geo), "first_vs_later_slots": G.first_window_counts(geo)}, indent=1))
        (args.out / "geometry.md").write_text(geometry_markdown(geo))
        print(geometry_markdown(geo))
    else:
        r = build(args.rows, args.out, args.n_boot, source=str(args.rows))
        print((args.out / "results.md").read_text())


if __name__ == "__main__":
    main()
