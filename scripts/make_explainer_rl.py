"""A narrated explainer of the RL controller: the belief column, the measured kernel, the observation, the network,
the reward, training, exploration, checkpoint choice and inference

    uv run scripts/make_explainer_rl.py --out video/rl/explainer-rl.mp4 --voice kokoro:af_heart

Uses scripts/make_explainer.py's renderer. Real data: the measured correlations (results/error-covariance-2026-11-18.json),
the fitted kernel (results/measured-kernel-2026-11-18.json) and a training run's validation curve
(results/qrdqn/r2-C2/curve.jsonl). Tracks, wind arrows and observation values are illustrations.
"""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_explainer as base
from make_explainer import BG, BLUE, GREEN, GREY, INK, MUTED, ORANGE, RED, ROOT, TRACK, balloon, bars, caption, clean, frame, ramp, smooth_field


def box(fig, x, y, w, h, text, colour, a=1.0, size=14, bold=False):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", transform=fig.transFigure, fc=colour, ec="none", alpha=min(0.2 * a, 0.6)))
    fig.text(x + w / 2, y + h / 2, text, fontsize=size, color=INK, ha="center", va="center", alpha=min(a, 1.0), linespacing=1.45, fontweight="bold" if bold else "normal")


def arrow(fig, x0, y0, x1, y1, a=1.0, colour=INK):
    fig.patches.append(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=20, color=colour, lw=1.8, alpha=a))


def matern32(r):
    return (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)


def scene_loop(fig, t, T):
    frame(fig, "The RL controller: one loop, every 3 minutes")
    steps = [("observe", "112 numbers", BLUE, 0.16), ("network", "QR-DQN", ORANGE, 0.3), ("act", "up / stay / down", GREEN, 0.44),
             ("the wind moves\nthe balloon", "3 minutes", GREY, 0.58), ("reward", "training only", RED, 0.7)]
    now = int(t * 1.1) % 5 if t > 0.82 * T else -1
    for k, (name, sub, colour, start) in enumerate(steps):
        a = ramp(t, start * T, start * T + 1)
        x = 0.05 + 0.19 * k
        box(fig, x, 0.46, 0.15, 0.2, name, colour, a * (2.2 if k == now else 1), size=16, bold=True)
        fig.text(x + 0.075, 0.41, sub, fontsize=12.5, color=MUTED, ha="center", alpha=min(a, 1.0))
        if k < 4:
            arrow(fig, x + 0.155, 0.56, x + 0.185, 0.56, ramp(t, steps[k + 1][3] * T, steps[k + 1][3] * T + 1))
    a = ramp(t, 0.78 * T, 0.82 * T)
    fig.patches.append(FancyArrowPatch((0.885, 0.44), (0.125, 0.44), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=20, color=MUTED, lw=1.5,
                                       alpha=a, connectionstyle="arc3,rad=-0.25"))
    fig.text(0.5, 0.235, "960 times per flight", fontsize=14, color=MUTED, ha="center", alpha=a)
    caption(fig, t, T, [(0, "From the bottom up"), (0.86, "Let's open each box")])


def scene_belief(fig, t, T):
    frame(fig, "Step 1: what does the balloon know about the wind?", "illustration; the settings (18 min, 48 readings, 18 levels, 5 m/s) are the code's")
    ax = fig.add_axes([0.04, 0.2, 0.4, 0.66])
    clean(ax, box=True)
    ax.set_aspect("equal")
    ax.set_xlim(-110, 110)
    ax.set_ylim(-110, 110)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.add_patch(Circle((0, 0), 50, fc="#d9f0e8", ec=GREEN, lw=1.5))
    i = 200 + int(ramp(t, 0.05 * T, 0.6 * T) * 500)
    ax.plot(TRACK[200 : i + 1, 0], TRACK[200 : i + 1, 1], color=ORANGE, lw=1.5, alpha=0.6)
    marks = np.arange(i - (i - 200) % 6, 199, -6)[:48]
    age = (i - marks) / (48 * 6)
    ax.scatter(TRACK[marks, 0], TRACK[marks, 1], s=34, color=BLUE, alpha=np.clip(1 - age, 0.12, 1), zorder=5, edgecolor="white", lw=0.5)
    balloon(ax, TRACK[i, 0], TRACK[i, 1], 5)
    ax.set_title("from above: readings along the track", fontsize=13, color=INK)
    fig.text(0.24, 0.155, f"readings kept: {len(marks):2d} of 48   (one every 18 min, last 14.4 h)", fontsize=12, color=BLUE, ha="center")

    show = ramp(t, 0.5 * T, 0.62 * T)
    col = fig.add_axes([0.5, 0.2, 0.2, 0.66])
    clean(col)
    levels = np.linspace(14.3, 20.2, 18)
    here = 9
    rng = np.random.default_rng(4)
    forecast = 6 * np.sin(1.1 * (levels - 14)) + rng.normal(0, 1.5, 18)
    weight = np.exp(-np.abs(levels - levels[here]) / 0.9)
    corrected = forecast + show * weight * 5.0
    col.barh(levels, forecast, height=0.22, color=GREY, alpha=0.8, label="forecast")
    if show > 0:
        col.barh(levels - 0.11, corrected, height=0.1, color=BLUE, alpha=show, label="corrected")
    col.axvline(0, color=INK, lw=0.6)
    col.plot(0, levels[here], "o", color=ORANGE, ms=11, zorder=6)
    col.set_xlim(-12, 14)
    col.set_xlabel("east wind (m/s)", color=MUTED)
    col.set_ylabel("altitude (km), 18 levels", color=MUTED)
    col.set_title("the column at the balloon", fontsize=13, color=INK)
    col.legend(loc="lower right", frameon=False, fontsize=10)
    un = fig.add_axes([0.74, 0.2, 0.1, 0.66])
    clean(un)
    un.barh(levels, 1 - show * weight * 0.92, height=0.22, color=RED, alpha=0.65)
    un.set_xlim(0, 1.05)
    un.set_yticks([])
    un.set_xlabel("uncertainty", color=MUTED)
    un.set_ylim(col.get_ylim())
    a = ramp(t, 0.8 * T, 0.84 * T)
    fig.text(0.855, 0.62, "corrected wind =\nforecast +\nK-weighted\n(reading −\nforecast)", fontsize=12, color=INK, alpha=a, linespacing=1.5)
    fig.text(0.855, 0.34, "certain near a\nrecent reading,\nuncertain far\nfrom one", fontsize=12.5, color=RED, alpha=a, linespacing=1.5)
    caption(fig, t, T, [(0, "The forecast is off by about 5 m/s"), (0.14, "Reading = true wind − forecast, where the balloon is"),
                        (0.5, "For each of 18 levels: what is the wind, and how sure am I?")])


def scene_kernel(fig, t, T):
    frame(fig, "The kernel K: how far does one reading's information reach?", "curves and table: measured on 8 weeks of ERA5, 10°S to 10°N")
    measured = json.loads((ROOT / "results/error-covariance-2026-11-18.json").read_text())
    k = json.loads((ROOT / "results/measured-kernel-2026-11-18.json").read_text())
    east_x, east = np.array(measured[0]["east_km"]), np.mean([r["east"] for r in measured], 0)
    north = np.mean([r["north"] for r in measured], 0)
    hours, time = np.array(measured[0]["hours"]), np.mean([r["time"] for r in measured], 0)
    first = 1 - ramp(t, 0.52 * T, 0.56 * T)
    if first > 0:
        field = smooth_field(11, 6)
        shift = int(ramp(t, 0.2 * T, 0.48 * T) * 8)
        for j, (f, name) in enumerate(((field, "error map: wind now\n− wind 24 h earlier"), (np.roll(field, 5 * shift, axis=1), f"the same map, shifted\n{shift * 222:,} km east"))):
            ax = fig.add_axes([0.04 + 0.2 * j, 0.42, 0.18, 0.32])
            ax.imshow(f, cmap="RdBu_r", vmin=-2.4, vmax=2.4, alpha=first * (1 if j == 0 else ramp(t, 0.18 * T, 0.22 * T)))
            ax.set_xticks([])
            ax.set_yticks([])
            clean(ax, box=True)
            ax.set_title(name, fontsize=11.5, color=INK, alpha=first * (1 if j == 0 else ramp(t, 0.18 * T, 0.22 * T)))
        fig.text(0.23, 0.3, "8 weeks of real wind, none of them the test week", fontsize=12.5, color=MUTED, ha="center", alpha=first)
        ax = fig.add_axes([0.52, 0.3, 0.42, 0.5])
        clean(ax, box=True)
        n = shift + 1 if t > 0.2 * T else 0
        ax.plot(east_x[:n], east[:n], "o", color=BLUE, ms=9, alpha=first, label="measured")
        fit = ramp(t, 0.44 * T, 0.5 * T)
        xs = np.linspace(0, 1800, 100)
        ax.plot(xs, matern32(xs / k["east_km"]), color=ORANGE, lw=2.5, alpha=fit * first, label=f"fitted curve (Matern 3/2, {k['east_km']:,.0f} km)")
        ax.set_xlim(-50, 1850)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("shift east (km)", color=MUTED, fontsize=12)
        ax.set_ylabel("how similar the two maps are (correlation)", color=MUTED, fontsize=12)
        ax.legend(loc="upper right", frameon=False, fontsize=11.5)
    second = ramp(t, 0.56 * T, 0.6 * T)
    if second > 0:
        xs = np.linspace(0, 1800, 100)
        ax1 = fig.add_axes([0.05, 0.3, 0.26, 0.46])
        clean(ax1, box=True)
        ax1.plot(east_x, east, "o", color=BLUE, alpha=second)
        ax1.plot(xs, matern32(xs / k["east_km"]), color=BLUE, lw=2, alpha=second)
        ax1.plot(east_x, north, "s", color=GREEN, alpha=second)
        ax1.plot(xs, matern32(xs / k["north_km"]), color=GREEN, lw=2, alpha=second)
        ax1.set_title(f"sideways: {k['east_km']:,.0f} km east, {k['north_km']:.0f} km north", fontsize=12.5, color=INK, alpha=second)
        ax1.set_xlabel("km apart", color=MUTED)
        a2 = ramp(t, 0.66 * T, 0.7 * T)
        ax2 = fig.add_axes([0.37, 0.3, 0.26, 0.46])
        clean(ax2, box=True)
        hs = np.linspace(0, 36, 100)
        ax2.plot(hours, time, "o", color=BLUE, ms=4, alpha=a2)
        ax2.plot(hs[hs <= 12], matern32(hs[hs <= 12] / k["hours"]), color=ORANGE, lw=3, alpha=a2)
        ax2.plot(hs, matern32(hs / k["hours"]), color=ORANGE, lw=1.2, ls="--", alpha=a2)
        ax2.axvline(12, color=MUTED, ls=":", alpha=a2)
        ax2.set_title(f"time: {k['hours']:.1f} h (fitted to the first 12 h)", fontsize=12.5, color=INK, alpha=a2)
        ax2.set_xlabel("hours apart", color=MUTED)
        a3 = ramp(t, 0.74 * T, 0.78 * T)
        ax3 = fig.add_axes([0.7, 0.3, 0.26, 0.46])
        lv = np.array(k["levels_km"])
        ax3.imshow(np.array(k["level_matrix"]), cmap="RdBu", vmin=-1, vmax=1, origin="lower", extent=(lv[0], lv[-1], lv[0], lv[-1]), alpha=a3)
        clean(ax3, box=True)
        ax3.set_title("altitude: the measured 18 × 18 table", fontsize=12.5, color=INK, alpha=a3)
        ax3.set_xlabel("altitude (km)", color=MUTED)
        fig.text(0.5, 0.17, "K  =  (error size)²  ×  sideways  ×  time  ×  altitude", fontsize=19, color=INK, ha="center", alpha=ramp(t, 0.9 * T, 0.94 * T))
    caption(fig, t, T, [(0.0, "We measured it from real data"), (0.18, "Slide the error map against itself; ask how similar"),
                        (0.44, "Fit a smooth curve so it is a valid kernel"), (0.56, "Three directions, three measurements"), (0.9, "")])


def scene_observation(fig, t, T):
    frame(fig, "Step 2: the observation is 112 numbers", "cell values are illustrative; the layout is the code's")
    a1 = ramp(t, 0.08 * T, 0.12 * T)
    names = ["altitude\n(0 to 1)", "sin of\ndirection", "cos of\ndirection", "distance\nd/(d+250)", "last: up", "last: stay", "last: down"]
    for j, name in enumerate(names):
        box(fig, 0.05, 0.76 - 0.085 * j, 0.14, 0.07, name, BLUE, a1, size=11)
    fig.text(0.12, 0.855, "7 about the balloon", fontsize=14, color=INK, ha="center", alpha=a1, fontweight="bold")
    a2 = ramp(t, 0.3 * T, 0.34 * T)
    ax = fig.add_axes([0.33, 0.17, 0.2, 0.66])
    level = int(round(8.5 + 6.5 * np.sin(0.25 * max(t - 0.4 * T, 0)))) if t > 0.4 * T else 9
    rng = np.random.default_rng(1)
    per_level = np.stack([rng.uniform(0.2, 1, 18), rng.uniform(0, 1, 18), rng.uniform(0.1, 0.7, 18)], 1)
    per_level[:, 0] = np.clip(np.abs(np.arange(18) - level) / 6, 0.05, 1)
    padded = np.concatenate([np.tile([0.0, 1.0, 1.0], (17, 1)), per_level, np.tile([0.0, 1.0, 1.0], (17, 1))])
    window = padded[level : level + 35]
    real = (np.arange(35) + level >= 17) & (np.arange(35) + level < 35)
    ax.imshow(np.where(real[:, None], window, np.nan), cmap="Blues", vmin=0, vmax=1.25, aspect="auto", origin="lower", alpha=a2)
    for row in np.where(~real)[0]:
        ax.add_patch(Rectangle((-0.5, row - 0.5), 3, 1, fc="#e9eaec", ec="white", lw=0.3, hatch="///", alpha=a2))
    ax.add_patch(Rectangle((-0.5, 16.5), 3, 1, fc="none", ec=ORANGE, lw=2.5, alpha=a2))
    ax.set_xticks(range(3), ["uncertainty", "angle to\nstation", "speed"], fontsize=10.5, color=INK)
    ax.set_yticks([0, 17, 34], ["slot 1", "slot 18: my level", "slot 35"], fontsize=11, color=INK)
    clean(ax, box=True)
    fig.text(0.43, 0.855, "105 about the wind: 35 slots × 3", fontsize=14, color=INK, ha="center", alpha=a2, fontweight="bold")
    side = fig.add_axes([0.58, 0.17, 0.05, 0.66])
    clean(side)
    side.set_xlim(0, 1)
    side.set_ylim(14.1, 20.4)
    lv = np.linspace(14.3, 20.2, 18)
    side.hlines(lv, 0.2, 0.8, color="#c8ccd1", lw=1)
    side.plot(0.5, lv[level], "o", color=ORANGE, ms=13, alpha=a2)
    side.set_xticks([])
    side.set_ylabel("the balloon's altitude (km)", color=MUTED)
    notes = [(0.4, "The window slides with the balloon,\nso slot 18 always means “where I am”", INK), (0.56, "Hatched = outside the flight band:\nfilled with “no good wind here”", MUTED),
             (0.66, "uncertainty: sd ÷ 5 m/s, 0 to 1\nangle: 0 = toward the station, 1 = away\nspeed: s ÷ (s + 30 m/s)", BLUE),
             (0.84, "Not in it: no map, no clock,\nno wind anywhere else", RED)]
    for j, (start, text, colour) in enumerate(notes):
        fig.text(0.67, 0.8 - 0.16 * j, text, fontsize=13, color=colour, alpha=ramp(t, start * T, start * T + 1), va="top", linespacing=1.45)


def scene_network(fig, t, T):
    frame(fig, "Step 3: the network predicts a range of outcomes per action", "quantile values are illustrative")
    sizes = [("112", "inputs", BLUE, 0.05), ("256", "hidden, ReLU", GREY, 0.14), ("256", "hidden, ReLU", GREY, 0.2), ("153", "outputs\n= 3 × 51", ORANGE, 0.28)]
    for j, (n, sub, colour, start) in enumerate(sizes):
        a = ramp(t, start * T, start * T + 1)
        h = 0.5 if n == "256" else 0.3
        box(fig, 0.05 + 0.105 * j, 0.5 - h / 2, 0.07, h, n, colour, a, size=18, bold=True)
        fig.text(0.085 + 0.105 * j, 0.5 - h / 2 - 0.035, sub, fontsize=11, color=MUTED, ha="center", va="top", alpha=a)
        if j < 3:
            arrow(fig, 0.125 + 0.105 * j, 0.5, 0.15 + 0.105 * j, 0.5, a)
    rng = np.random.default_rng(2)
    spec = [("up", 62, 16), ("stay", 48, 9), ("down", 55, 24)]
    best = 0
    for j, (name, mean, spread) in enumerate(spec):
        a = ramp(t, (0.36 + 0.03 * j) * T, (0.4 + 0.03 * j) * T)
        ax = fig.add_axes([0.52, 0.66 - 0.215 * j, 0.3, 0.16])
        clean(ax, box=True)
        q = np.sort(mean + spread * rng.standard_normal(51))
        ax.scatter(q, np.zeros(51), s=22, color=BLUE, alpha=0.7 * a)
        m = ramp(t, 0.72 * T, 0.76 * T)
        ax.axvline(q.mean(), color=ORANGE, lw=3, alpha=m)
        ax.set_xlim(0, 120)
        ax.set_yticks([])
        ax.set_ylabel(name, fontsize=15, color=INK, rotation=0, ha="right", va="center", alpha=a)
        if j < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("future reward expected after this action (51 guesses, bad luck → good luck)", color=MUTED, fontsize=11)
        fig.text(0.84, 0.74 - 0.215 * j, f"average {q.mean():.0f}", fontsize=15, color=ORANGE, alpha=m, va="center", fontweight="bold" if j == best else "normal")
        if j == best:
            fig.text(0.84, 0.69, "← highest: take it", fontsize=13, color=GREEN, alpha=ramp(t, 0.86 * T, 0.9 * T), va="center")
    caption(fig, t, T, [(0.0, "Small: 2 hidden layers of 256 units"), (0.28, "For each action: 51 numbers describing the range of future reward"),
                        (0.72, "To act: average the 51, pick the highest average")])


def scene_reward(fig, t, T):
    frame(fig, "What it predicts: reward, about 7 hours ahead")
    ax = fig.add_axes([0.07, 0.25, 0.4, 0.55])
    clean(ax, box=True)
    d = np.linspace(0, 450, 300)
    n = max(2, int(ramp(t, 0.06 * T, 0.4 * T) * 300))
    r = np.where(d <= 50, 1.0, 0.4 * 2 ** (-(d - 50) / 100))
    ax.plot(d[:n], r[:n], color=GREEN, lw=3)
    ax.axvspan(0, 50, color=GREEN, alpha=0.12)
    for x, y, label, start in ((50, 0.4, "0.4 just outside", 0.24), (150, 0.2, "0.2 at 150 km", 0.32), (250, 0.1, "0.1 at 250 km", 0.38)):
        a = ramp(t, start * T, start * T + 0.8)
        ax.plot(x, y, "o", color=INK, alpha=a)
        ax.annotate(label, (x, y), (x + 25, y + 0.09), fontsize=12, color=INK, alpha=a)
    ax.text(25, 1.04, "1", fontsize=16, color=GREEN, ha="center")
    ax.set_xlim(0, 450)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("distance from the station (km)", color=MUTED, fontsize=12)
    ax.set_title("reward for one step", fontsize=14, color=INK)
    a = ramp(t, 0.5 * T, 0.56 * T)
    ax2 = fig.add_axes([0.56, 0.25, 0.4, 0.55])
    clean(ax2, box=True)
    h = np.linspace(0, 30, 300)
    w = 0.993 ** (h * 20)
    ax2.fill_between(h, w, color=BLUE, alpha=0.25 * a)
    ax2.plot(h, w, color=BLUE, lw=3, alpha=a)
    ax2.axvline(1 / (1 - 0.993) / 20, color=ORANGE, lw=2, ls="--", alpha=ramp(t, 0.78 * T, 0.82 * T))
    ax2.text(7.6, 0.8, "about 7 hours\n(1 ÷ 0.007 = 143 steps)", color=ORANGE, fontsize=13, alpha=ramp(t, 0.78 * T, 0.82 * T))
    ax2.set_xlabel("hours into the future", color=MUTED, fontsize=12)
    ax2.set_title("how much a future reward counts (× 0.993 per step)", fontsize=14, color=INK, alpha=a)
    ax2.set_xlim(0, 30)
    ax2.set_ylim(0, 1.05)
    ax2.set_visible(a > 0)
    caption(fig, t, T, [(0.0, "1 inside the 50 km circle"), (0.2, "Outside: starts at 0.4, halves every 100 km"), (0.5, "Later rewards count less")])


def scene_training(fig, t, T):
    frame(fig, "Training: fly, remember, replay, nudge")
    stages = [(0.03, 0.56, 0.17, 0.24, "128 balloons\nfly at once", "2,048 launch points\nin the simulator", GREEN, 0.04),
              (0.26, 0.56, 0.17, 0.24, "memory", "the last 2 million steps:\nsaw, did, reward, saw next", GREY, 0.2),
              (0.49, 0.56, 0.17, 0.24, "draw 32", "favouring the ones it\npredicted worst", BLUE, 0.38),
              (0.72, 0.56, 0.24, 0.24, "build a target", "next 5 rewards\n+ prediction 5 steps later\n(from a frozen copy)", ORANGE, 0.5),
              (0.72, 0.2, 0.24, 0.2, "nudge the 51 numbers\ntoward the target", "learning rate 5 × 10⁻⁵", RED, 0.68)]
    for x, y, w, h, name, sub, colour, start in stages:
        a = ramp(t, start * T, start * T + 1)
        box(fig, x, y, w, h, "", colour, a)
        fig.text(x + w / 2, y + h * 0.72, name, fontsize=15, color=INK, ha="center", va="center", alpha=a, fontweight="bold", linespacing=1.3)
        fig.text(x + w / 2, y + h * 0.3, sub, fontsize=11.5, color=MUTED, ha="center", va="center", alpha=a, linespacing=1.4)
    for (x0, x1), start in (((0.205, 0.255), 0.2), ((0.435, 0.485), 0.38), ((0.665, 0.715), 0.5)):
        arrow(fig, x0, 0.68, x1, 0.68, ramp(t, start * T, start * T + 1))
    arrow(fig, 0.84, 0.55, 0.84, 0.415, ramp(t, 0.68 * T, 0.68 * T + 1))
    facts = [(0.44, "1 update for every 4 new steps"), (0.6, "frozen copy refreshed every 100 updates"), (0.8, "one run: 40 million steps, about 10 million updates"),
             (0.88, "1 to 2 hours on one GPU")]
    for j, (start, text) in enumerate(facts):
        fig.text(0.05, 0.42 - 0.065 * j, "•  " + text, fontsize=14.5, color=INK, alpha=ramp(t, start * T, start * T + 1))


def scene_explore(fig, t, T):
    frame(fig, "Exploration: mostly its own policy, with random detours", "illustrative altitude trace; the 80%, 4 h and 2 h are the code's")
    ax = fig.add_axes([0.08, 0.3, 0.86, 0.48])
    clean(ax, box=True)
    hours = np.linspace(0, 48, 961)
    rng = np.random.default_rng(5)
    alt = np.full(961, 17.3)
    for i in range(1, 961):
        exploring = (hours[i] % 6) >= 4
        alt[i] = np.clip(alt[i - 1] + (rng.normal(0, 0.035) if exploring else 0.012 * np.sin(hours[i] * 0.9) + rng.normal(0, 0.004)), 14.3, 20.2)
    for h0 in range(0, 48, 6):
        ax.axvspan(h0 + 4, h0 + 6, color=RED, alpha=0.13 * ramp(t, 0.42 * T, 0.48 * T))
    n = max(2, int(ramp(t, 0.1 * T, 0.8 * T) * 961))
    ax.plot(hours[:n], alt[:n], color=ORANGE, lw=2)
    ax.set_xlim(0, 48)
    ax.set_ylim(14.3, 20.2)
    ax.set_xlabel("hours into the flight", color=MUTED, fontsize=12)
    ax.set_ylabel("altitude (km)", color=MUTED, fontsize=12)
    ax.set_xticks(range(0, 49, 6))
    a = ramp(t, 0.42 * T, 0.48 * T)
    fig.text(0.3, 0.81, "white: 4 h following the policy", fontsize=14, color=INK, ha="center", alpha=a)
    fig.text(0.68, 0.81, "red: 2 h of a random walk in altitude", fontsize=14, color=RED, ha="center", alpha=a)
    caption(fig, t, T, [(0.0, "Only following its own guesses, it would never try anything new"), (0.3, "80% of training flights are exploratory"),
                        (0.84, "The other 20% follow the policy all the way")])


def scene_select(fig, t, T):
    frame(fig, "Which weights do we keep?", "validation curve: a real run (setup C, training seed 2)")
    rows = [json.loads(line) for line in (ROOT / "results/qrdqn/r2-C2/curve.jsonl").read_text().splitlines()[1:]]
    x = np.array([r["transitions"] for r in rows]) / 1e6
    reward = np.array([r["reward"] for r in rows])
    vx = np.array([r["transitions"] for r in rows if "validation_twr50" in r]) / 1e6
    v = np.array([r["validation_twr50"] for r in rows if "validation_twr50" in r])
    ax = fig.add_axes([0.07, 0.25, 0.52, 0.55])
    clean(ax, box=True)
    n = max(2, int(ramp(t, 0.03 * T, 0.5 * T) * len(x)))
    ax.plot(x[:n], reward[:n], color=GREY, lw=1.2, label="training reward per step (with exploration)")
    seen = vx <= x[n - 1]
    ax.plot(vx[seen], v[seen], "o-", color=BLUE, lw=2, ms=7, label="validation: time within 50 km, 64 launches")
    if seen.all():
        best = int(np.argmax(v))
        a = ramp(t, 0.52 * T, 0.56 * T)
        ax.plot(vx[best], v[best], "o", color=ORANGE, ms=17, mfc="none", mew=3, alpha=a)
        ax.annotate(f"best: {v[best]:.3f}\nkeep these weights", (vx[best], v[best]), (vx[best] - 13, v[best] - 0.11), fontsize=13, color=ORANGE, alpha=a)
    ax.set_xlim(0, 41)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("training steps (millions)", color=MUTED, fontsize=12)
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    splits = [(0.1, "train", "2,048 launches\nseeds 100,000 +", GREEN), (0.3, "validate", "64 launches, seeds 200,000 +\nevery 2.56 million steps\nno exploration", BLUE),
              (0.6, "test", "32 launches, seeds 0–31\nflown once, at the end", ORANGE)]
    for j, (start, name, sub, colour) in enumerate(splits):
        a = ramp(t, start * T, start * T + 1)
        box(fig, 0.65, 0.66 - 0.2 * j, 0.31, 0.16, "", colour, a)
        fig.text(0.67, 0.74 - 0.2 * j, name, fontsize=16, color=INK, alpha=a, fontweight="bold", va="center")
        fig.text(0.76, 0.74 - 0.2 * j, sub, fontsize=11.5, color=MUTED, alpha=a, va="center", linespacing=1.4)
    caption(fig, t, T, [(0.0, "Training, validation and test launches never overlap"),
                        (0.78, "Fidelity experiment: train and validate inside the wrong copy, test in the real wind")])


def scene_inference(fig, t, T):
    frame(fig, "Inference: what happens at test time")
    last = ramp(t, 0.78 * T, 0.82 * T)
    keep = 1 - last
    steps = [(0.06, "1", "Take a reading, if 18 minutes have passed"), (0.16, "2", "Correct the wind column with the last 48 readings"),
             (0.27, "3", "Build the 112 numbers"), (0.36, "4", "Run the network once: 3 × 51 numbers"), (0.45, "5", "Average per action, take the highest")]
    for j, (start, n, text) in enumerate(steps):
        a = ramp(t, start * T, start * T + 1) * keep
        box(fig, 0.08, 0.72 - 0.105 * j, 0.05, 0.08, n, BLUE, a, size=18, bold=True)
        fig.text(0.15, 0.76 - 0.105 * j, text, fontsize=16.5, color=INK, alpha=a, va="center")
    a = ramp(t, 0.55 * T, 0.6 * T) * keep
    box(fig, 0.62, 0.52, 0.32, 0.26, "No learning\nNo exploration\nNo planning, no look-ahead", RED, a, size=15)
    a = ramp(t, 0.66 * T, 0.7 * T) * keep
    box(fig, 0.62, 0.26, 0.32, 0.2, "Almost free per step.\nMPC re-optimises a 12 h plan\nfrom 100 starts", GREY, a, size=13.5)
    if last > 0:
        ax = fig.add_axes([0.36, 0.3, 0.54, 0.5])
        bars(ax, ["MPC on the true wind", "RL (QR-DQN), 5 seeds", "MPC, 12 h", "greedy (MPC, 3 h)", "coast"], [0.438, 0.315, 0.293, 0.271, 0.081],
             [GREEN, ORANGE, BLUE, "#8ab4f8", GREY], grow=last, xmax=0.55, fmt="{:.3f}")
        ax.set_xlabel("time within 50 km, 32 test launches, real wind", color=MUTED, fontsize=12)
    caption(fig, t, T, [(0.0, "Every 3 minutes, the same five steps"), (0.8, "0.315 ± 0.012 across seeds, against MPC's 0.293")])


SCENES = [
    (scene_loop, "This is how the learned controller works, from the bottom up. Every three minutes, the same loop runs. "
                 "The balloon builds an observation. A neural network turns it into scores for three actions. It takes the best one: up, stay, or down. "
                 "The real wind then moves the balloon for three minutes. And during training, it gets a reward. "
                 "That loop runs nine hundred and sixty times per flight. Let's open each box."),
    (scene_belief, "Start with what the balloon knows about the wind. It has a forecast, which is wrong by about five metres per second. "
                   "Every eighteen minutes it takes a reading: the true wind, minus the forecast, at the spot where it is. "
                   "It keeps the last forty eight readings, which is about fourteen hours. "
                   "Then it looks at the column of air directly above and below itself. For each of the eighteen altitude levels, it asks: "
                   "given my readings, what is the wind here, and how sure am I? "
                   "Readings that are close in distance, in time, and in altitude count the most. "
                   "The answer is a corrected wind, and an uncertainty, for every level. Certain near a recent reading. Uncertain far from one."),
    (scene_kernel, "How much should one reading count somewhere else? That is called the kernel, and we measured it from real data. "
                   "Take eight weeks of real wind. At every point, compute the error: the wind now, minus the wind twenty four hours earlier. "
                   "Now slide that error map against itself. Shift it two hundred kilometres east, and ask how similar the two maps are. "
                   "That is one point on the curve. Shift further, and the similarity falls. "
                   "Then fit a smooth curve through the points, so the result is a mathematically valid kernel. "
                   "We do this in three directions. Sideways, the fitted lengths are one thousand and fifty five kilometres east, and seven hundred and fifteen north. "
                   "In time, ten point eight hours, fitted only to the first twelve hours. "
                   "In altitude, we keep the measured table itself, eighteen levels by eighteen. Blue means the errors agree. Red means they are opposite. "
                   "The full kernel is the error size squared, times those three."),
    (scene_observation, "Now the observation. It is one hundred and twelve numbers. "
                        "Seven describe the balloon: its altitude, the direction to the station as a sine and a cosine, the distance to the station, "
                        "and its last action. "
                        "The other one hundred and five describe the wind column: thirty five slots, with three numbers each. "
                        "The slots are centred on the balloon's own level. As the balloon climbs or sinks, the window slides with it, "
                        "so the middle slot always means: where I am. "
                        "Slots that fall outside the flight band are filled with a fixed value that means: no good wind here. "
                        "In each slot there are three numbers. How uncertain the wind is. The angle between that wind and the direction to the station. And its speed. "
                        "Notice what is not in the observation. No map. No clock. No wind anywhere else. Just this one column."),
    (scene_network, "The network is small. One hundred and twelve inputs. Two hidden layers of two hundred and fifty six units. "
                    "And one hundred and fifty three outputs. Why one hundred and fifty three? "
                    "For each of the three actions, it predicts fifty one numbers. "
                    "Together, those fifty one describe the range of future reward it expects after taking that action, from bad luck to good luck. "
                    "That is the quantile part of the name, Q R D Q N. "
                    "To act, it averages the fifty one numbers for each action, and picks the action with the highest average."),
    (scene_reward, "What is it predicting? Reward. Each step inside the fifty kilometre circle is worth one. "
                   "Outside, the reward drops to zero point four, and then halves every hundred kilometres. So being a little outside is much better than being far away. "
                   "Future rewards count for less. Each step ahead is multiplied by zero point nine nine three. "
                   "That means the agent effectively cares about the next seven hours or so."),
    (scene_training, "Now, training. One hundred and twenty eight balloons fly at the same time in the simulator, starting from two thousand and forty eight different launch points. "
                     "Every step, each balloon's experience goes into a memory: what it saw, what it did, the reward, and what it saw next. The memory holds the last two million steps. "
                     "For every four new steps, the network does one update. It draws thirty two memories, favouring the ones it predicted worst. "
                     "For each one, it builds a target: the next five rewards, plus its own prediction five steps later. "
                     "That prediction comes from a frozen copy of the network, refreshed every hundred updates, which keeps learning stable. "
                     "Then it nudges its fifty one numbers toward the target. "
                     "One run is forty million steps, about ten million updates, and takes one to two hours on a single G P U."),
    (scene_explore, "If the agent only followed its own guesses, it would never try anything new. "
                    "So eighty percent of training flights are exploratory. "
                    "They alternate: four hours following the policy, then two hours of a random walk in altitude, and repeat. "
                    "The other twenty percent follow the policy all the way."),
    (scene_select, "Which weights do we keep? There are three separate sets of launches. Training uses two thousand and forty eight. "
                   "Every two and a half million steps, we pause, and fly sixty four validation launches, with no exploration. "
                   "At the end, we keep the weights that scored best on validation. "
                   "Only then do we fly the thirty two test launches, once. So the test launches never choose anything. "
                   "In the fidelity experiment, training and validation both happen inside the wrong copy of the wind, and the test is in the real wind."),
    (scene_inference, "Finally, inference: what happens at test time. Every three minutes, five steps. "
                      "Take a reading, if eighteen minutes have passed. Correct the wind column using the last forty eight readings. "
                      "Build the one hundred and twelve numbers. Run the network once. Average per action, and take the highest. "
                      "There is no learning, no exploration, and no planning. "
                      "That makes each decision almost free, while M P C re-optimises a twelve hour plan. "
                      "The result, over five training seeds: zero point three one five of the time within fifty kilometres, against zero point two nine three for M P C."),
]

base.SCENES = SCENES

if __name__ == "__main__":
    base.main()
