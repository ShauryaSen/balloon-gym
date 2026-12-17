"""A narrated explainer video of the fidelity experiment: balloon, task, score, MPC, forecast error, readings, RL, results

    uv run scripts/make_explainer.py --out video/explainer.mp4 --voice kokoro:af_heart   (or a macOS voice: Samantha)

Each scene is a narration (macOS `say`) and a drawing function of time; a scene lasts as long as its narration.
The flight tracks, wind arrows and error textures are illustrations, not simulator output. The numbers, the
measured altitude correlation (results/measured-kernel-2026-11-18.json) and the last figure are the real results.
"""

import argparse
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

FPS, W, H = 12, 1280, 720
INK, MUTED, BG = "#1b1f24", "#5f6670", "#fcfcfa"
GREY, BLUE, ORANGE, GREEN, RED = "#9aa0a6", "#1a73e8", "#E69F00", "#009E73", "#d5483a"
ROOT = Path(__file__).resolve().parents[1]


def ramp(t: float, a: float, b: float) -> float:
    """0 before a, 1 after b, smooth between (seconds)"""
    x = float(np.clip((t - a) / max(b - a, 1e-6), 0.0, 1.0))
    return x * x * (3 - 2 * x)


def frame(fig, title: str, note: str = "") -> None:
    fig.clf()
    fig.patch.set_facecolor(BG)
    fig.text(0.04, 0.915, title, fontsize=25, fontweight="bold", color=INK)
    if note:
        fig.text(0.96, 0.03, note, fontsize=9, color=MUTED, ha="right")


def caption(fig, t: float, T: float, lines: list[tuple[float, str]]) -> None:
    """The line whose start fraction was passed most recently, at the bottom"""
    now = [text for start, text in lines if t / T >= start]
    if now:
        fig.text(0.5, 0.075, now[-1], fontsize=17, color=INK, ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.5", fc="#eef1f4", ec="none"))


def clean(ax, box: bool = False) -> None:
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_visible(box)
        s.set_color("#c8ccd1")
    ax.tick_params(colors=MUTED, labelsize=10)


def balloon(ax, x: float, y: float, r: float, aspect: float = 1.0) -> None:
    ax.add_patch(Ellipse((x, y), 2 * r, 2 * r * aspect, fc=ORANGE, ec="white", lw=1.5, zorder=6))
    ax.plot([x, x], [y - r * aspect, y - 1.9 * r * aspect], color=INK, lw=1, zorder=5)
    ax.add_patch(Rectangle((x - 0.25 * r, y - 2.3 * r * aspect), 0.5 * r, 0.4 * r * aspect, fc=INK, zorder=6))


def bars(ax, names: list[str], values: list[float], colours: list[str], grow: float = 1.0, xmax: float = 1.0, fmt: str = "{:.2f}") -> None:
    y = np.arange(len(names))[::-1]
    ax.barh(y, [v * grow for v in values], color=colours, height=0.6)
    for yi, v in zip(y, values):
        ax.text(v * grow + 0.012 * xmax, yi, fmt.format(v), va="center", fontsize=14, color=INK, alpha=grow)
    ax.set_yticks(y, names, fontsize=13, color=INK)
    ax.set_xlim(0, xmax)
    clean(ax)
    ax.tick_params(left=False)


# --- the illustrations' shared pieces ---------------------------------------------------------------------------

LEVELS = np.linspace(14.3, 20.2, 9)
WIND_U = 11 * np.sin(1.25 * (LEVELS - 14.0)) + 2  # km/h scaled for the drawing: east wind by altitude


def wind_u(z: float) -> float:
    return float(np.interp(z, LEVELS, WIND_U))


def station_track(n: int = 961) -> np.ndarray:
    s = np.linspace(0, 10, n)
    x = 38 * np.sin(0.9 * s) + 24 * np.sin(2.3 * s + 1) + 10 * np.sin(0.31 * s)
    y = 34 * np.cos(0.7 * s) - 34 + 30 * np.sin(1.9 * s) + 14 * np.sin(0.45 * s)
    return np.stack([x, y], 1)


TRACK = station_track()
INSIDE = np.hypot(TRACK[:, 0], TRACK[:, 1]) < 50


def smooth_field(seed: int, scale: float, n: int = 96, stretch: float = 1.0) -> np.ndarray:
    """Random field with a Gaussian spectrum: larger scale is smoother"""
    rng = np.random.default_rng(seed)
    kx, ky = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))
    spectrum = np.exp(-((kx * scale * stretch) ** 2 + (ky * scale) ** 2) * 40)
    f = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * spectrum).real
    return f / f.std()


def rough_field(seed: int, n: int = 96) -> np.ndarray:
    """A Matern-1/2-like field: power-law spectrum, jagged"""
    rng = np.random.default_rng(seed)
    kx, ky = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))
    spectrum = 1.0 / (1e-3 + kx**2 + ky**2) ** 0.75
    f = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * spectrum).real
    return f / f.std()


# --- scenes -----------------------------------------------------------------------------------------------------


def scene_balloon(fig, t, T):
    frame(fig, "A balloon steers by changing altitude", "illustration")
    ax = fig.add_axes([0.09, 0.2, 0.84, 0.66])
    clean(ax)
    ax.set_xlim(-330, 330)
    ax.set_ylim(13.9, 20.7)
    ax.set_ylabel("altitude (km)", color=MUTED, fontsize=12)
    ax.set_xticks([])
    show = ramp(t, 0.22 * T, 0.34 * T)
    for z, u in zip(LEVELS, WIND_U):
        ax.axhline(z, color="#e3e6ea", lw=1, zorder=0)
        for x0 in (-260, -90, 90, 260):
            ax.add_patch(FancyArrowPatch((x0 - 3.2 * u * show, z), (x0 + 3.2 * u * show, z), arrowstyle="-|>", mutation_scale=13,
                                         color=BLUE if u > 0 else RED, alpha=0.55 * show, lw=1.6))
    # the balloon: hold, climb to an eastward level, drop to a westward one
    times = np.array([0, 0.45, 0.58, 0.74, 0.86, 1.0]) * T
    alts = np.array([17.3, 17.3, 19.4, 19.4, 16.5, 16.5])
    ts = np.linspace(0, t, max(2, int(t * 20)))
    zs = np.interp(ts, times, alts)
    xs = np.concatenate([[0], np.cumsum(np.array([wind_u(z) for z in zs[:-1]]) * np.diff(ts) / T * 55)]) + 60
    ax.plot(xs, zs, color=ORANGE, lw=2, alpha=0.6)
    balloon(ax, xs[-1], zs[-1], 9, aspect=6.8 / 660 * 1.9)
    caption(fig, t, T, [(0, "No engine: it drifts with the wind"), (0.22, "The wind differs at every altitude"),
                        (0.45, "Go up: ride an eastward wind"), (0.74, "Go down: ride a westward wind"),
                        (0.9, "Choosing altitude = choosing the wind")])


def scene_task(fig, t, T):
    frame(fig, "The task: station keeping", "illustrative track")
    ax = fig.add_axes([0.05, 0.16, 0.5, 0.72])
    clean(ax)
    ax.set_aspect("equal")
    ax.set_xlim(-130, 130)
    ax.set_ylim(-130, 130)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.add_patch(Circle((0, 0), 50, fc="#d9f0e8", ec=GREEN, lw=2))
    ax.plot(0, 0, "+", color=GREEN, ms=12, mew=2)
    ax.annotate("50 km", (35.4, 35.4), (70, 78), fontsize=13, color=GREEN, arrowprops=dict(arrowstyle="-", color=GREEN))
    i = int(ramp(t, 0.12 * T, 0.97 * T) * 960)
    ax.plot(TRACK[: i + 1, 0], TRACK[: i + 1, 1], color=ORANGE, lw=1.8)
    balloon(ax, TRACK[i, 0], TRACK[i, 1], 6)
    fig.text(0.6, 0.78, f"hour {i * 3 / 60:4.1f} of 48", fontsize=22, color=INK, family="monospace")
    fig.text(0.6, 0.71, f"decision {i:3d} of 960", fontsize=22, color=INK, family="monospace")
    fig.text(0.6, 0.6, "Every 3 minutes, one of:", fontsize=16, color=MUTED)
    step = np.diff(TRACK[:, 1], prepend=TRACK[0, 1])
    pick = 0 if step[i] > 0.12 else 2 if step[i] < -0.12 else 1
    for k, name in enumerate(("up", "stay", "down")):
        on = k == pick and i > 0
        fig.patches.append(FancyBboxPatch((0.6 + 0.115 * k, 0.47), 0.1, 0.09, boxstyle="round,pad=0.005", transform=fig.transFigure,
                                          fc=BLUE if on else "#eef1f4", ec="none"))
        fig.text(0.65 + 0.115 * k, 0.515, name, fontsize=18, ha="center", va="center", color="white" if on else INK)
    a = ramp(t, 0.7 * T, 0.78 * T)
    fig.text(0.6, 0.37, "Climb limit: 18 m per step\n(1.1 km per 3 hours)", fontsize=16, color=INK, alpha=a, linespacing=1.5)
    fig.text(0.6, 0.24, "32 launches, 10°S to 10°N\nERA5 wind, July 2021", fontsize=14, color=MUTED, alpha=a, linespacing=1.5)
    caption(fig, t, T, [(0, "Stay within 50 km of the launch point for 48 hours")])


def scene_score(fig, t, T):
    frame(fig, "The score: TWR50, then control lost", "track is an illustration; the numbers are measured")
    first = 1 - ramp(t, 0.36 * T, 0.42 * T)
    if first > 0:
        ax = fig.add_axes([0.05, 0.3, 0.38, 0.55])
        clean(ax)
        ax.set_aspect("equal")
        ax.set_xlim(-130, 130)
        ax.set_ylim(-130, 130)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.add_patch(Circle((0, 0), 50, fc="#d9f0e8", ec=GREEN, lw=2, alpha=first))
        i = int(ramp(t, 0.02 * T, 0.3 * T) * 960)
        for inside, colour in ((True, GREEN), (False, RED)):
            m = INSIDE[: i + 1] == inside
            ax.scatter(TRACK[: i + 1][m, 0], TRACK[: i + 1][m, 1], s=5, color=colour, alpha=first)
        bar = fig.add_axes([0.48, 0.52, 0.46, 0.07])
        bar.imshow(INSIDE[None, : i + 1], aspect="auto", cmap=matplotlib.colors.ListedColormap([RED, GREEN]), vmin=0, vmax=1,
                   extent=(0, (i + 1) / 20, 0, 1), alpha=first)
        bar.set_xlim(0, 48)
        bar.set_yticks([])
        bar.set_xlabel("hours", color=MUTED)
        clean(bar)
        fig.text(0.48, 0.68, f"inside the circle {INSIDE[: i + 1].mean():.0%} of the time", fontsize=22, color=INK, alpha=first)
        fig.text(0.48, 0.4, "TWR50 = share of time within 50 km", fontsize=16, color=MUTED, alpha=first)
    second = ramp(t, 0.42 * T, 0.48 * T)
    if second > 0:
        ax = fig.add_axes([0.3, 0.45, 0.62, 0.36])
        g1, g2, g3 = ramp(t, 0.44 * T, 0.5 * T), ramp(t, 0.66 * T, 0.72 * T), ramp(t, 0.52 * T, 0.58 * T)
        bars(ax, ["MPC on the true wind", "a controller on a wrong wind", "coast (never steers)"], [0.44, 0.29, 0.08], [GREEN, BLUE, GREY], xmax=0.55)
        ax.patches[0].set_alpha(g1), ax.patches[1].set_alpha(g2), ax.patches[2].set_alpha(g3)
        for txt, g in zip(ax.texts, (g1, g2, g3)):
            txt.set_alpha(g)
        ax.set_xlabel("TWR50", color=MUTED, fontsize=12)
        a = ramp(t, 0.74 * T, 0.8 * T)
        ax.annotate("", (0.29, 2.42), (0.44, 2.42), arrowprops=dict(arrowstyle="<->", color=RED, lw=2, alpha=a))
        ax.annotate("", (0.08, 2.62), (0.44, 2.62), arrowprops=dict(arrowstyle="<->", color=INK, lw=2, alpha=a))
        ax.set_ylim(-0.6, 2.9)
        fig.text(0.5, 0.3, r"control lost $=\ \frac{0.44\ -\ 0.29}{0.44\ -\ 0.08}\ =\ 0.41$", fontsize=26, color=INK, ha="center", alpha=a)
        fig.text(0.5, 0.2, "0 = nothing lost        1 = no better than drifting", fontsize=15, color=MUTED, ha="center", alpha=ramp(t, 0.86 * T, 0.9 * T))


def scene_mpc(fig, t, T):
    frame(fig, "MPC: plan 12 hours, fly 72 minutes, replan", "illustration")
    ax = fig.add_axes([0.04, 0.16, 0.52, 0.72])
    clean(ax)
    ax.set_aspect("equal")
    ax.set_xlim(-175, 175)
    ax.set_ylim(-175, 175)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.add_patch(Circle((0, 0), 50, fc="#d9f0e8", ec=GREEN, lw=2))
    rng = np.random.default_rng(3)
    start = np.array([125.0, -105.0])
    drifts = [np.array([14.0, 18.0]), np.array([-16.0, 12.0]), np.array([12.0, -10.0]), np.array([-6.0, 8.0]), np.array([3.0, 4.0])]
    cycle = 0.62 * T / len(drifts)
    t0 = 0.14 * T
    flown = [start]
    s = np.linspace(0, 1, 40)
    for k, drift in enumerate(drifts):
        local = t - t0 - k * cycle
        if local < 0:
            break
        to_station = np.arctan2(-start[1], -start[0])
        angles = to_station + np.linspace(-2.6, 2.6, 13)
        bends = rng.uniform(-1.2, 1.2, 13)
        bends[6] = 0.35
        reach = min(170.0, np.hypot(*start) + 25)
        show, best, fly = ramp(local, 0, 0.3 * cycle), ramp(local, 0.3 * cycle, 0.5 * cycle), ramp(local, 0.55 * cycle, 0.95 * cycle)
        last = local < cycle
        plan = None
        for j, (a, b) in enumerate(zip(angles, bends)):
            path = start + reach * s[:, None] * np.stack([np.cos(a + b * s), np.sin(a + b * s)], 1)
            if j == 6:
                plan = path
            elif last:
                n = max(2, int(show * 40))
                ax.plot(path[:n, 0], path[:n, 1], color=GREY, lw=1, alpha=0.5 * (1 - 0.7 * best))
        if last:
            ax.plot(plan[:, 0], plan[:, 1], "--", color=BLUE, lw=2.5, alpha=max(best, 0.3 * show))
        n_fly = 11  # the first 72 min of 12 h is a tenth; drawn longer so it can be seen
        real = plan[: n_fly + 1] + drift * s[: n_fly + 1, None] * 3.5
        m = max(1, int(round(fly * n_fly)))
        ax.plot(real[: m + 1, 0], real[: m + 1, 1], color=ORANGE, lw=3)
        flown.append(real[m])
        start = real[n_fly]
    now = flown[-1]
    balloon(ax, now[0], now[1], 8)
    lines = [(0.02, "It has a wind model"), (0.14, "Imagine the next 12 hours: 240 moves"), (0.3, "100 starting plans, each improved\nby gradient descent"),
             (0.48, "Fly only the first 72 minutes of the best plan"), (0.6, "Then plan again from where it really is"),
             (0.76, "Plans on its model. Flies in the real wind.")]
    for k, (start_frac, text) in enumerate(lines):
        fig.text(0.6, 0.8 - (0.0, 0.095, 0.19, 0.31, 0.405, 0.5)[k], text, fontsize=15.5, va="top", linespacing=1.3, color=INK if k < 5 else RED, alpha=ramp(t, start_frac * T, start_frac * T + 1),
                 fontweight="bold" if k == 5 else "normal")
    a = ramp(t, 0.3 * T, 0.34 * T)
    fig.text(0.6, 0.22, "- - -  planned path", fontsize=13, color=BLUE, alpha=a)
    fig.text(0.6, 0.18, "——  path actually flown", fontsize=13, color=ORANGE, alpha=a)
    caption(fig, t, T, [(0.84, "If the wind model is wrong, the plan is wrong")])


def scene_forecast(fig, t, T):
    frame(fig, "The forecast is wrong. How wrong, and in what way?", "fields are illustrations; 5 m/s and 0.80 are measured")
    truth = smooth_field(1, 9)
    err = smooth_field(2, 5) * 0.55
    first = 1 - ramp(t, 0.36 * T, 0.41 * T)
    if first > 0:
        for k, (field, name, start) in enumerate(((truth, "true wind", 0.0), (truth - err, "forecast\n(the wind 24 h earlier)", 0.1), (err, "error = truth − forecast\nabout 5 m/s", 0.22))):
            a = ramp(t, start * T, start * T + 1.2) * first
            ax = fig.add_axes([0.06 + 0.31 * k, 0.3, 0.26, 0.46])
            ax.imshow(field, cmap="RdBu_r", vmin=-2.4, vmax=2.4, alpha=a)
            ax.set_xticks([])
            ax.set_yticks([])
            clean(ax, box=True)
            ax.set_title(name, fontsize=15, color=INK, alpha=a)
        fig.text(0.335, 0.53, "−", fontsize=34, color=INK, ha="center", alpha=ramp(t, 0.1 * T, 0.14 * T) * first)
        fig.text(0.645, 0.53, "=", fontsize=34, color=INK, ha="center", alpha=ramp(t, 0.22 * T, 0.26 * T) * first)
    second = ramp(t, 0.41 * T, 0.46 * T) * (1 - ramp(t, 0.84 * T, 0.88 * T))
    if second > 0:
        models = ((smooth_field(5, 3) * 0.6 + rough_field(6) * 0.6, "BLE simplex noise", "5 layers of smooth noise", 0.42),
                  (rough_field(7), "BLE's GP", "jagged, 357 km, 9.6 h", 0.5),
                  (smooth_field(8, 5), "our GP, fitted to ERA5", "smooth, 544 km, 9.1 h", 0.58),
                  (smooth_field(9, 8, stretch=1.5), "real: 24 h earlier, rescaled", "the real pattern, any strength", 0.34))
        order = (3, 0, 1, 2)
        for slot, k in enumerate(order):
            field, name, sub, start = models[k]
            a = ramp(t, start * T, start * T + 1.0) * second
            ax = fig.add_axes([0.05 + 0.235 * slot, 0.38, 0.2, 0.355])
            ax.imshow(field, cmap="RdBu_r", vmin=-2.4, vmax=2.4, alpha=a)
            ax.set_xticks([])
            ax.set_yticks([])
            clean(ax, box=True)
            ax.set_title(name, fontsize=13.5, color=INK, alpha=a)
            ax.set_xlabel(sub, fontsize=11.5, color=MUTED, alpha=a)
        fig.text(0.5, 0.25, "Each one scaled to the same size:   0.5    1    2    3.5    5  m/s", fontsize=17, color=INK, ha="center",
                 alpha=ramp(t, 0.68 * T, 0.72 * T) * second)
    third = ramp(t, 0.88 * T, 0.92 * T)
    if third > 0:
        ax = fig.add_axes([0.32, 0.4, 0.58, 0.3])
        bars(ax, ["MPC on the true wind", "MPC on the raw day-old forecast"], [0.0, 0.80], [GREEN, GREY], grow=third)
        ax.set_xlabel("control lost", color=MUTED, fontsize=12)
    caption(fig, t, T, [(0.0, "A real controller never has the true wind"), (0.34, "Four ways to build the error"), (0.88, "Uncorrected, the forecast costs 80% of the control")])


def scene_readings(fig, t, T):
    frame(fig, "Readings: the balloon corrects its own forecast", "correlations measured on 8 weeks of ERA5, 10°S to 10°N")
    k = json.loads((ROOT / "results/measured-kernel-2026-11-18.json").read_text())
    levels, matrix = np.array(k["levels_km"]), np.array(k["level_matrix"])
    here = int(np.argmin(np.abs(levels - 17.2)))
    column = matrix[here] / matrix[here, here]
    last = ramp(t, 0.86 * T, 0.9 * T)
    keep = 1 - last
    ax = fig.add_axes([0.04, 0.2, 0.44, 0.64])
    clean(ax, box=True)
    ax.set_aspect("equal")
    ax.set_xlim(-1700, 1700)
    ax.set_ylim(-1250, 1250)
    ax.set_xlabel("km east", color=MUTED)
    ax.set_ylabel("km north", color=MUTED)
    grow = ramp(t, 0.3 * T, 0.48 * T)
    xx, yy = np.meshgrid(np.linspace(-1700, 1700, 160), np.linspace(-1250, 1250, 120))
    corr = np.exp(-np.hypot(xx / 1330, yy / 890) / max(grow, 0.02))
    ax.imshow(corr, extent=(-1700, 1700, -1250, 1250), cmap="Blues", vmin=0, vmax=1.3, alpha=0.9 * keep * (grow > 0), origin="lower")
    if grow > 0.95:
        ax.add_patch(Ellipse((0, 0), 2 * 1330, 2 * 890, fc="none", ec=BLUE, lw=1.5, ls="--", alpha=keep))
        ax.text(0, 950, "1,330 km east, 890 km north", color=BLUE, fontsize=13, ha="center", alpha=keep)
    pulse = (t * 1.2) % 1.0
    if 0.04 * T < t < 0.86 * T:
        ax.add_patch(Circle((0, 0), 60 + 260 * pulse, fc="none", ec=ORANGE, lw=2, alpha=1 - pulse))
    balloon(ax, 0, 0, 55)
    ax.set_title("from above", fontsize=14, color=INK, alpha=keep)
    col = fig.add_axes([0.54, 0.2, 0.12, 0.64])
    clean(col)
    show = ramp(t, 0.56 * T, 0.7 * T)
    n = int(round(show * len(levels)))
    order = np.argsort(np.abs(levels - levels[here]))[:n]
    col.barh(levels[order], column[order], height=0.3, color=[BLUE if c > 0 else RED for c in column[order]], alpha=keep)
    col.axvline(0, color=INK, lw=0.8)
    col.plot(1.0, levels[here], "o", color=ORANGE, ms=10, alpha=keep)
    col.set_xlim(-0.5, 1.1)
    col.set_ylim(14.1, 20.4)
    col.set_ylabel("altitude (km)", color=MUTED)
    col.set_xlabel("correlation", color=MUTED)
    col.set_title("in altitude", fontsize=14, color=INK, alpha=keep)
    facts = [(0.04, "Every 18 min: measure the wind here", INK), (0.16, "reading − forecast = the error here", INK),
             (0.34, "Sideways: similar for ~1,000 km", BLUE), (0.5, "In time: about 13 hours", BLUE),
             (0.58, "In altitude: about 1 km …", BLUE), (0.68, "… and it flips sign 2–3 km away", RED)]
    for j, (start, text, colour) in enumerate(facts):
        fig.text(0.685, 0.78 - 0.085 * j, text, fontsize=12.5, color=colour, alpha=ramp(t, start * T, start * T + 1) * keep)
    if last > 0:
        fig.patches.append(Rectangle((0, 0.13), 1, 0.75, transform=fig.transFigure, fc=BG, ec="none", alpha=last, zorder=10))
        res = fig.add_axes([0.36, 0.4, 0.54, 0.32], zorder=11)
        bars(res, ["forecast alone", "forecast + readings"], [0.80, 0.41], [GREY, BLUE], grow=last)
        res.set_xlabel("control lost (MPC)", color=MUTED, fontsize=12)
    caption(fig, t, T, [(0.0, "The balloon carries a wind sensor"), (0.24, "How far does one reading's knowledge reach?"),
                        (0.76, "Correct the forecast: strongly nearby, fading with distance"), (0.88, "Readings win back about half the loss")])


def scene_rl(fig, t, T):
    frame(fig, "RL: QR-DQN, the published BLE agent", "observation values are illustrative; scores are measured (5 seeds, 32 launches)")
    last = ramp(t, 0.8 * T, 0.84 * T)
    keep = 1 - last
    rng = np.random.default_rng(0)
    table = np.clip(np.stack([np.abs(np.arange(18) - 9) / 9 + rng.uniform(0, 0.15, 18), rng.uniform(0, 1, 18), rng.uniform(0.1, 0.8, 18)], 1), 0, 1)
    ax = fig.add_axes([0.06, 0.2, 0.17, 0.62])
    reveal = int(ramp(t, 0.1 * T, 0.3 * T) * 3 + 0.999)
    shown = np.full_like(table, np.nan)
    shown[:, :reveal] = table[:, :reveal]
    ax.imshow(shown[::-1], cmap="Blues", vmin=0, vmax=1.2, aspect="auto", alpha=keep)
    ax.set_xticks(range(3), ["uncertainty", "angle to\nstation", "speed"], fontsize=10.5, color=INK)
    ax.set_yticks([0, 8.5, 17], ["20.2 km", "balloon", "14.3 km"], fontsize=11, color=INK)
    ax.add_patch(Rectangle((-0.5, 8), 3, 1, fc="none", ec=ORANGE, lw=2.5, alpha=keep))
    clean(ax, box=True)
    ax.set_title("corrected wind column\n18 levels × 3 numbers", fontsize=13, color=INK, alpha=keep)
    fig.text(0.385, 0.33, "+ 7 more numbers: altitude,\ndirection and distance to\nthe station, last action", fontsize=12, color=MUTED, ha="center", va="top", linespacing=1.4,
             alpha=ramp(t, 0.3 * T, 0.34 * T) * keep)
    a = ramp(t, 0.36 * T, 0.4 * T) * keep
    fig.patches.append(FancyBboxPatch((0.31, 0.42), 0.15, 0.18, boxstyle="round,pad=0.01", transform=fig.transFigure, fc="#eef1f4", ec=INK, alpha=a))
    fig.text(0.385, 0.51, "QR-DQN\n3 layers × 256", fontsize=15, color=INK, ha="center", va="center", alpha=a)
    fig.text(0.275, 0.505, "→", fontsize=30, color=INK, ha="center", va="center", alpha=a)
    fig.text(0.495, 0.505, "→", fontsize=30, color=INK, ha="center", va="center", alpha=a)
    pick = int(t * 1.3) % 3
    for j, name in enumerate(("up", "stay", "down")):
        on = j == pick
        fig.patches.append(FancyBboxPatch((0.53, 0.59 - 0.1 * j), 0.09, 0.075, boxstyle="round,pad=0.005", transform=fig.transFigure,
                                          fc=BLUE if on else "#eef1f4", ec="none", alpha=a))
        fig.text(0.575, 0.6275 - 0.1 * j, name, fontsize=16, ha="center", va="center", color="white" if on else INK, alpha=a)
    b = ramp(t, 0.5 * T, 0.54 * T) * keep
    rw = fig.add_axes([0.7, 0.36, 0.25, 0.36])
    d = np.linspace(0, 400, 200)
    rw.plot(d, np.where(d < 50, 1.0, 0.4 * 2 ** (-(d - 50) / 100)), color=GREEN, lw=2.5, alpha=b)
    rw.axvline(50, color=GREEN, ls=":", alpha=b)
    rw.set_xlabel("distance from station (km)", color=MUTED)
    rw.set_ylim(0, 1.1)
    rw.set_title("reward each step", fontsize=13, color=INK, alpha=b)
    clean(rw, box=True)
    rw.set_visible(b > 0)
    fig.text(0.825, 0.24, "trained on 40 million steps", fontsize=13.5, color=INK, ha="center", alpha=ramp(t, 0.66 * T, 0.7 * T) * keep)
    if last > 0:
        fig.patches.append(Rectangle((0, 0.13), 1, 0.75, transform=fig.transFigure, fc=BG, ec="none", alpha=last, zorder=10))
        res = fig.add_axes([0.36, 0.3, 0.54, 0.5], zorder=11)
        bars(res, ["MPC on the true wind", "RL (QR-DQN)", "MPC, 12 h", "greedy (MPC, 3 h)", "coast"], [0.438, 0.315, 0.293, 0.271, 0.081],
             [GREEN, ORANGE, BLUE, "#8ab4f8", GREY], grow=last, xmax=0.55, fmt="{:.3f}")
        res.set_xlabel("TWR50 on the real wind (forecast + readings for RL, MPC and greedy)", color=MUTED, fontsize=11)
    caption(fig, t, T, [(0.0, "The second controller learns instead of planning"), (0.1, "What it sees every 3 minutes"),
                        (0.5, "Reward: 1 inside 50 km, falling off outside"), (0.82, "RL 0.315 vs MPC 0.293: a tie within noise")])


def scene_experiment(fig, t, T):
    frame(fig, "The experiment: how wrong can the wind model be?")

    def box(x, y, w, h, text, colour, start, size=14.5):
        a = ramp(t, start * T, start * T + 1)
        fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", transform=fig.transFigure, fc=colour, ec="none", alpha=0.18 * a))
        fig.text(x + w / 2, y + h / 2, text, fontsize=size, color=INK, ha="center", va="center", alpha=a, linespacing=1.5)

    def arrow(x0, y0, x1, y1, start):
        fig.patches.append(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, color=INK, lw=1.8,
                                           alpha=ramp(t, start * T, start * T + 1)))

    box(0.04, 0.44, 0.16, 0.2, "true wind\n(ERA5)", GREEN, 0.0)
    arrow(0.21, 0.54, 0.255, 0.54, 0.08)
    box(0.265, 0.3, 0.2, 0.48, "a copy, wrong\nin one way:\n\nfewer altitude levels\nfewer frames in time\na coarser grid\na forecast error", GREY, 0.08, 13.5)
    arrow(0.475, 0.62, 0.525, 0.68, 0.42)
    arrow(0.475, 0.46, 0.525, 0.4, 0.52)
    box(0.535, 0.61, 0.2, 0.16, "MPC plans\non the copy", BLUE, 0.42)
    box(0.535, 0.31, 0.2, 0.16, "RL trains\ninside the copy", ORANGE, 0.52)
    arrow(0.745, 0.68, 0.79, 0.59, 0.64)
    arrow(0.745, 0.4, 0.79, 0.49, 0.64)
    box(0.8, 0.44, 0.165, 0.2, "fly in the\ntrue wind", GREEN, 0.64)
    fig.text(0.8825, 0.35, "↓", fontsize=26, ha="center", color=INK, alpha=ramp(t, 0.8 * T, 0.84 * T))
    fig.text(0.8825, 0.27, "control lost", fontsize=18, ha="center", color=RED, fontweight="bold", alpha=ramp(t, 0.8 * T, 0.84 * T))
    caption(fig, t, T, [(0.0, "Make copies of the true wind, each wrong in exactly one way"), (0.42, "MPC: the copy is the wind it plans on"),
                        (0.52, "RL: the copy is the simulator it trains in"), (0.64, "Both are then flown in the real wind")])


def scene_results(fig, t, T):
    frame(fig, "Results")
    image = plt.imread(ROOT / "figures/fidelity/rl-vs-mpc.png")[130:]
    ax = fig.add_axes([0.01, 0.42, 0.98, 0.46])
    ax.imshow(image, alpha=ramp(t, 0, 1.2))
    ax.axis("off")
    h, w = image.shape[:2]
    panels = {"all": (0.045, 0.99), "levels": (0.045, 0.34), "rest": (0.345, 0.99)}
    stages = [(0.2, 0.42, "all", BLUE, "1. Readings roughly halve MPC's loss everywhere (grey → blue)"),
              (0.42, 0.68, "rest", ORANGE, "2. RL barely cares about forecast error, frames or grid in its simulator:\n    at test time it still sees the real forecast and readings"),
              (0.68, 0.88, "levels", RED, "3. RL does care about altitude levels: 3 or fewer and it does worse than MPC;\n    with 1 level it loses everything")]
    for j, (start, end, which, colour, text) in enumerate(stages):
        a = ramp(t, start * T, start * T + 1)
        if start * T <= t < end * T:
            x0, x1 = panels[which]
            ax.add_patch(Rectangle((x0 * w, 0.02 * h), (x1 - x0) * w, 0.96 * h, fc="none", ec=colour, lw=3))
        fig.text(0.06, 0.36 - 0.105 * j, text, fontsize=15, color=INK, alpha=a, va="top", linespacing=1.4)
    fig.text(0.06, 0.03, "One July week in the tropics, 32 launches, RL: 3–5 training seeds per copy.", fontsize=12.5, color=MUTED,
             alpha=ramp(t, 0.88 * T, 0.92 * T))


SCENES = [
    (scene_balloon, "A stratospheric balloon has no engine. It drifts wherever the wind takes it. The only thing it can do is go up, or go down. "
                    "But the wind blows in different directions at different altitudes. So if the balloon climbs, it rides one wind. "
                    "If it descends, it rides another. Choosing an altitude is choosing a wind. That is the whole control problem."),
    (scene_task, "Our task is station keeping. The balloon launches near the equator, and tries to stay within fifty kilometres of its launch point, "
                 "for forty eight hours. Every three minutes it picks one of three actions: up, stay, or down. That is nine hundred and sixty decisions "
                 "per flight. It can climb at most eighteen metres per step, which is about one kilometre in three hours. "
                 "We fly thirty two launches, in real wind data from July twenty twenty one."),
    (scene_score, "The score is called T W R fifty. It is simply the share of the flight spent inside the circle. "
                  "Now, three reference numbers. M P C planning on the true wind scores zero point four four. "
                  "A balloon that never steers, which we call coast, scores zero point zero eight. "
                  "A controller using a wrong wind model lands somewhere in between, say zero point two nine. "
                  "Control lost is how far it fell from the top, as a share of the whole gap. Here, that is zero point four one. "
                  "Zero means nothing lost. One means no better than drifting."),
    (scene_mpc, "The first controller is model predictive control, or M P C. It has a wind model. From where the balloon is, it imagines the next "
                "twelve hours, two hundred and forty moves, and searches for the altitude plan that keeps it closest to the station. "
                "It starts from one hundred different plans, and improves each one by gradient descent. "
                "Then it flies only the first seventy two minutes of the best plan, looks at where it really ended up, and plans again. "
                "Notice the key point. It plans on its wind model, but it flies in the real wind. If the model is wrong, the plan is wrong."),
    (scene_forecast, "A real controller never has the true wind. It has a forecast. The forecast, subtracted from the truth, is the error. "
                     "Our stand in for a real forecast is the wind from twenty four hours earlier. Its error is about five metres per second. "
                     "We also build the error three synthetic ways. The simplex noise from Google's Balloon Learning Environment. "
                     "A random field drawn from that environment's Gaussian process, which is jagged. "
                     "And our own Gaussian process, fitted to real errors, which is smooth. "
                     "Each one is scaled to the same size, from half a metre per second up to five, so only the shape differs. "
                     "If M P C plans on the raw day old forecast, it loses eighty percent of its control."),
    (scene_readings, "But the balloon carries a wind sensor. Every eighteen minutes it measures the true wind where it is, and compares it with the "
                     "forecast. The difference is the forecast's error, at that one point. The question is: how far does that knowledge reach? "
                     "We measured it, on eight weeks of real data. Sideways, the error stays similar for about thirteen hundred kilometres east, "
                     "and nine hundred north. In time, for about thirteen hours. "
                     "In altitude, only about one kilometre. And two to three kilometres above or below, the error flips sign. "
                     "So the balloon corrects its forecast around itself, strongly nearby, and fading with distance. "
                     "With readings, M P C's loss drops from zero point eight, to zero point four one."),
    (scene_rl, "The second controller learns, instead of planning. It is Q R D Q N, the published agent from the Balloon Learning Environment. "
               "Every three minutes it looks at the corrected wind column at its own position. For each of eighteen altitude levels, it sees "
               "how uncertain the wind is, the wind's angle to the station, and its speed. It also knows its altitude, and the direction and "
               "distance to the station. From that it chooses up, stay, or down. "
               "Its reward is one inside the circle, falling off with distance outside. It trains on forty million steps of simulated flight. "
               "On the real wind it scores zero point three one five, against zero point two nine three for M P C. That is a tie, within the noise."),
    (scene_experiment, "Now, the experiment. We ask: how wrong can a wind model be, before control suffers? "
                       "We make copies of the true wind, each wrong in exactly one way. Fewer altitude levels. Fewer frames in time. A coarser grid. "
                       "Or a forecast error. For M P C, the copy is the wind it plans on. For R L, the copy is the simulator it trains in. "
                       "Both are then flown in the real wind, and we measure the control lost."),
    (scene_results, "Here are the results. Lower is better. Grey is M P C without readings. Blue is M P C with readings. Orange is R L. "
                    "Three things to remember. One. Readings roughly halve M P C's loss, everywhere. "
                    "Two. R L barely cares about forecast error, coarse time, or a coarse grid in its training simulator. "
                    "That is probably because at test time, it still sees the real forecast and the real readings. "
                    "Three. R L does care about altitude levels. Trained with three levels or fewer, it does worse than M P C. "
                    "And with one level, it loses everything. "
                    "All of this is one July week in the tropics, with thirty two launches."),
]


def render(job: tuple[int, str, str, int]) -> str:
    index, work, voice, rate = job
    draw, text = SCENES[index]
    audio, video, out = f"{work}/{index}.aiff", f"{work}/{index}-silent.mp4", f"{work}/{index}.mp4"
    if voice.startswith("kokoro:"):  # a local neural voice, scripts/kokoro_say.py
        audio = f"{work}/{index}.wav"
        subprocess.run(["uv", "run", "--no-project", "--python", "3.12", "--with", "kokoro-onnx", "--with", "soundfile", "python",
                        str(ROOT / "scripts/kokoro_say.py"), voice.removeprefix("kokoro:"), audio, text, f"{rate / 172:.2f}"], check=True)
    else:
        subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", audio, text], check=True)
    seconds = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", audio],
                                   capture_output=True, text=True, check=True).stdout)
    T = seconds + 1.0
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                             "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20", video], stdin=subprocess.PIPE)
    for i in range(int(T * FPS)):
        draw(fig, i / FPS, T)
        fig.canvas.draw()
        pipe.stdin.write(fig.canvas.buffer_rgba())
    pipe.stdin.close()
    pipe.wait()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", audio, "-af", "adelay=300|300,apad", "-t", f"{T:.2f}",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "1", out], check=True)
    return out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--out", default="video/explainer.mp4")
    ask.add_argument("--voice", default="Samantha")
    ask.add_argument("--rate", type=int, default=172, help="words per minute")
    ask.add_argument("--only", type=int, nargs="*", help="scene numbers, to preview some")
    ask.add_argument("--still", type=float, help="write one PNG per chosen scene at this fraction of its length, no video")
    a = ask.parse_args()
    out = Path(a.out)
    work = out.parent / "parts"
    work.mkdir(parents=True, exist_ok=True)
    chosen = a.only if a.only is not None else list(range(len(SCENES)))
    if a.still is not None:
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        for i in chosen:
            SCENES[i][0](fig, a.still * 40.0, 40.0)
            fig.savefig(work / f"still-{i}-{a.still:g}.png")
        return
    with Pool(min(len(chosen), 6)) as pool:
        parts = pool.map(render, [(i, str(work), a.voice, a.rate) for i in chosen])
    (work / "list.txt").write_text("".join(f"file '{Path(p).resolve()}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(work / "list.txt"), "-c", "copy", str(out)], check=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
