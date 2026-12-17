"""loon1: tables (tables.md) and figures from flights.json, nothing else read.

    python build.py [flights.json]

Writes, next to the json: tables.md, error_by_pressure.png, divergence.png, error_hist.png.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREY = "#2a6fbb", "#d9822b", "#777777"


def f(c, nd=2):
    return f"{c['value']:.{nd}f} [{c['lo']:.{nd}f}, {c['hi']:.{nd}f}]"


def err_table(rows):
    out = ["| Group | Flights | Samples | Bias u | Bias v | s.d. u | s.d. v | RMS u | RMS v | RMS vector |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in rows:
        out.append(f"| {name} | {s['n_flights']} | {s['n_samples']:,} | {f(s['bias_u'])} | {f(s['bias_v'])} | "
                   f"{f(s['sd_u'])} | {f(s['sd_v'])} | {f(s['rms_u'])} | {f(s['rms_v'])} | {f(s['rms_vector'])} |")
    return "\n".join(out)


def tables(d):
    A, C, Bd = d["A"], d["C"], d["B"]
    cov = d["coverage"]
    sv = d["sanity_velocity"]
    t = ["# loon1 tables (built by build.py from flights.json; m/s unless stated; [95 % bootstrap over flights])", ""]
    t += ["## Coverage", "",
          f"{cov['samples']:,} samples (10-min thinned) from {cov['flights']} flights, {cov['flight_hours']:,.0f} "
          f"flight-hours, {cov['windows']} ERA5 windows. Samples per year: "
          + ", ".join(f"{y}: {n:,}" for y, n in cov["years"].items()) + ". Flights per class: "
          + ", ".join(f"{c} {n}" for c, n in cov["flight_classes"].items()) + ". Pressure 1/10/50/90/99 %: "
          + "/".join(map(str, cov["pressure_hpa_pct"])) + " hPa; latitude: " + "/".join(map(str, cov["lat_pct"])) + ".", ""]
    t += ["## Sanity check: Loon velocity against our own finite difference of its GPS fixes (fix − Loon)", "",
          err_table([("all", sv)]), "",
          f"Correlation u {sv['corr_u']:.4f}, v {sv['corr_v']:.4f}; same sign where |Loon| > 2 m/s: "
          f"{100 * sv['same_sign_where_abs_gt_2']:.2f} %; median fix interval {sv['fd_dt_s_median']:.0f} s.", ""]
    t += ["## A. ERA5 (now) − Loon", "", err_table([("all", A["all"])]), "",
          f"Loon RMS wind per component {A['loon_rms_per_component']:.1f}; correlation ERA5 vs Loon u {A['corr_u']:.3f}, "
          f"v {A['corr_v']:.3f}.", "", "By pressure (hPa):", "", err_table(list(A["by_pressure"].items())), "",
          "By latitude:", "", err_table(list(A["by_latitude"].items())), "", "By year:", "",
          err_table(list(A["by_year"].items())), ""]
    ac = A["autocorr_time"]
    t += ["Error autocorrelation along a flight, e-folding time (h): "
          f"u {f(ac['efold_h_u'], 1)}, v {f(ac['efold_h_v'], 1)}, mean of the two {f(ac['efold_h_mean'], 1)}.", ""]
    sp = A["autocorr_space"]
    if isinstance(sp, list):
        t += ["Error correlation between different balloons, same hour, |Δp| ≤ 5 hPa:", "",
              "| Separation km | Sample pairs | Balloon pairs | ρ u | ρ v |", "|---|---|---|---|---|"]
        for r in sp:
            if r:
                t.append(f"| {r['sep_km'][0]}–{r['sep_km'][1]} | {r['pairs']:,} | {r['balloon_pairs']:,} | "
                         f"{f(r['rho_u'])} | {f(r['rho_v'])} |")
        t.append("")
    t += ["## C. Day-old ERA5 (24 h earlier, same place and altitude)", "",
          err_table([("ERA5(t−24 h) − Loon", C["day_old_minus_loon"]),
                     ("ERA5(t) − Loon, same samples", C["now_minus_loon_same_samples"]),
                     ("ERA5(t−24 h) − ERA5(t)", C["day_old_minus_era5_now"])]), ""]
    t += ["## B. Shadow balloon in ERA5 against the real balloon (km)", "",
          "| Hours | Segments | Flights | Months | Sim − real distance, median | 10 % | 90 % | Real displacement, median | "
          "Ratio, median | Own-velocity check, median / 99 % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in Bd["rows"]:
        t.append(f"| {r['h']} | {r['segments']:,} | {r['flights']} | {r['months']} | {f(r['sim_km']['p50'], 0)} | "
                 f"{f(r['sim_km']['p10'], 0)} | {f(r['sim_km']['p90'], 0)} | {f(r['real_km']['p50'], 0)} | "
                 f"{f(r['ratio']['p50'])} | {r['own_km']['p50']['value']:.2f} / {r['own_km_p99']:.2f} |")
    hb = d.get("window_bootstrap")
    if hb:
        t += ["", f"## Headline numbers with intervals from resampling whole ERA5 windows ({hb['n_windows']} ten-day "
              "windows; conservative, since balloons of one fleet share weather; the Flights column counts windows here)", "",
              err_table([("A: ERA5 − Loon", hb["A"]), ("C: ERA5(t−24 h) − Loon", hb["C_day_old_minus_loon"]),
                         ("ERA5(t−24 h) − ERA5(t)", hb["C_day_old_minus_era5_now"])]), "",
              "| Hours | Sim − real, median km | Real displacement, median km | Ratio, median |", "|---|---|---|---|"]
        for r in hb["B"]:
            t.append(f"| {r['h']} | {f(r['sim_km_p50'], 0)} | {f(r['real_km_p50'], 0)} | {f(r['ratio_p50'])} |")
    arco = d.get("arco")
    if arco:
        t += ["", "## Cross-check: native ERA5 (ARCO, 0.25°, hourly) against the benchmark's copy, same samples", "",
              err_table([("benchmark copy − Loon", arco["pool_minus_loon"]), ("native ERA5 − Loon", arco["arco_minus_loon"]),
                         ("benchmark copy − native", arco["pool_minus_arco"])]), "",
              "Ten-day windows starting " + ", ".join(w.replace(" ff.", "") for w in arco["windows"]) + "."]
    st = d.get("stations")
    if st:
        t += ["", "## D. Real Loon segments that stayed within 300 km of a point for 48 h (pointer only)", "",
              f"{st['n_segments']} segments from {st['n_flights']} flights. Fraction of time within 50 km of the "
              f"segment's own centroid (chosen after the fact, so optimistic): mean {st['within50_mean']:.2f}, "
              "10/25/50/75/90 %: " + "/".join(f"{x:.2f}" for x in st["within50_pct"]) + ". Top 15:", "",
              "| Flight | Start (UTC) | Lat | Lon | Median p (hPa) | Max km from centroid | Within 50 km |",
              "|---|---|---|---|---|---|---|"]
        for r in st["segments"][:15]:
            t.append(f"| {r['flight']} | {r['start_utc']} | {r['lat']} | {r['lon']} | {r['p_hpa_median']} | "
                     f"{r['max_km']} | {r['within50']:.2f} |")
    return "\n".join(t) + "\n"


def band(lab):
    a, b = lab.split("-")
    return 0.5 * (float(a) + float(b))


def fig_pressure(d, out):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharey=True)
    for ax, comp in zip(axes, "uv"):
        for key, src, color, lab in [("A", d["A"]["by_pressure_fine"], BLUE, "ERA5 now"),
                                     ("C", d["C"]["by_pressure"], ORANGE, "ERA5 24 h earlier")]:
            p = np.array([band(k) for k in src])
            for stat, ls in [("rms", "-"), ("bias", ":")]:
                v = np.array([s[f"{stat}_{comp}"]["value"] for s in src.values()])
                lo = np.array([s[f"{stat}_{comp}"]["lo"] for s in src.values()])
                hi = np.array([s[f"{stat}_{comp}"]["hi"] for s in src.values()])
                ax.plot(v, p, ls, color=color, label=f"{lab}, {'RMS' if stat == 'rms' else 'bias'}")
                ax.fill_betweenx(p, lo, hi, color=color, alpha=0.15, lw=0)
        ax.axvline(3.2, color=GREY, lw=1, ls="--", label="benchmark σ = 3.2")
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel(f"ERA5 − Loon, {comp} (m/s)")
        ax.set_title(f"{'Zonal' if comp == 'u' else 'Meridional'} wind")
    axes[0].set_ylabel("Pressure (hPa)")
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("ERA5 minus Loon, by pressure (95 % bootstrap over flights)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def fig_divergence(d, out):
    rows = d["B"]["rows"]
    h = np.array([r["h"] for r in rows])
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for key, color, lab in [("sim_km", BLUE, "Shadow balloon in ERA5 to real balloon"),
                            ("real_km", GREY, "Real balloon's own displacement")]:
        med = np.array([r[key]["p50"]["value"] for r in rows])
        ax.plot(h, med, "o-", color=color, label=f"{lab} (median)")
        ax.fill_between(h, [r[key]["p10"]["value"] for r in rows], [r[key]["p90"]["value"] for r in rows],
                        color=color, alpha=0.15, lw=0, label="10–90 %")
    ax.set_xlabel("Hours after start")
    ax.set_ylabel("Distance (km)")
    ax.set_xticks(h)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Trajectory divergence, real Loon flights", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def fig_hist(d, out):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, comp in zip(axes, "uv"):
        for src, color, lab in [(d["A"]["hist"], BLUE, "ERA5 now"), (d["C"]["hist"], ORANGE, "ERA5 24 h earlier")]:
            e = np.array(src["edges"])
            c = np.array(src[comp], float)
            ax.step(e[:-1], c / c.sum() / np.diff(e), where="post", color=color, label=lab)
        x = np.linspace(-20, 20, 400)
        ax.plot(x, np.exp(-x ** 2 / (2 * 3.2 ** 2)) / (3.2 * np.sqrt(2 * np.pi)), "--", color=GREY, lw=1,
                label="Gaussian σ = 3.2")
        ax.set_xlabel(f"{comp}: ERA5 − Loon (m/s)")
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "flights.json"
    d = json.loads(path.read_text())
    for extra in ("stations", "arco"):
        p = path.resolve().parent / f"{extra}.json"
        if p.exists():
            d[extra] = json.loads(p.read_text())
    out = path.resolve().parent
    (out / "tables.md").write_text(tables(d))
    fig_pressure(d, out / "error_by_pressure.png")
    fig_divergence(d, out / "divergence.png")
    fig_hist(d, out / "error_hist.png")
    print("wrote", out / "tables.md")


if __name__ == "__main__":
    main()
