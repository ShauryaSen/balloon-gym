"""What the RL policy observes: the 112 numbers of balloon_sim/station_env.py: observe(), on one example moment

    uv run scripts/plot_observation.py --out figures/rl/observation.png

The layout, formulas and constants are the code's. The moment drawn (where the balloon and station are, the wind
at each level, how sure the belief is) is made up, to have numbers to show.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

INK, MUTED, BG = "#1b1f24", "#5f6670", "#fcfcfa"
BLUE, ORANGE, GREEN, RED, GREY = "#1a73e8", "#E69F00", "#009E73", "#d5483a", "#9aa0a6"
L = 18


def example():
    levels = np.linspace(14.3, 20.2, L)
    here = 7
    bearing, distance = 40.0, 80.0  # the station: degrees from north toward east, km
    toward = bearing + 150 * np.cos(0.42 * (np.arange(L) - 10.5))  # the direction each level's wind blows toward
    speed = 6 + 5 * np.sin(0.5 * np.arange(L)) + 2.5 * np.cos(1.3 * np.arange(L))
    sd = 1 - 0.86 * np.exp(-np.abs(levels - levels[here]) / 0.9)
    angle = np.abs((toward - bearing + 180) % 360 - 180) / 180
    return levels, here, bearing, distance, toward, speed, sd, angle


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("--out", default="figures/rl/observation.png")
    a = ask.parse_args()
    levels, here, bearing, distance, toward, speed, sd, angle = example()
    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    fig.text(0.03, 0.955, "What the RL policy sees: 112 numbers, every 3 minutes", fontsize=24, fontweight="bold", color=INK)
    fig.text(0.03, 0.922, "7 numbers about the balloon  +  35 altitude slots × 3 numbers about the wind in each.   Example moment; the layout and formulas are the code's "
             "(station_env.py, observe).", fontsize=11.5, color=MUTED)

    # --- A. the 7 numbers about the balloon ---------------------------------------------------------------------
    fig.text(0.03, 0.865, "①  7 numbers about the balloon", fontsize=16, fontweight="bold", color=BLUE)
    ax = fig.add_axes([0.03, 0.5, 0.2, 0.34])
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.set_xlim(-60, 110)
    ax.set_ylim(-30, 125)
    ax.axis("off")
    sx, sy = distance * np.sin(np.radians(bearing)), distance * np.cos(np.radians(bearing))
    ax.add_patch(Circle((sx, sy), 50, fc="#d9f0e8", ec=GREEN, lw=1.5))
    ax.plot(sx, sy, "+", color=GREEN, ms=12, mew=2.5)
    ax.text(sx, sy + 9, "station", color=GREEN, fontsize=11, ha="center")
    ax.add_patch(FancyArrowPatch((0, 0), (sx * 0.9, sy * 0.9), arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.8))
    ax.plot([0, 0], [0, 38], color=MUTED, lw=1, ls=":")
    ax.text(0, 42, "N", color=MUTED, fontsize=10, ha="center")
    ax.text(-22, 20, f"{bearing:.0f}°", color=INK, fontsize=11)
    ax.text(sx * 0.5 + 8, sy * 0.5 - 8, f"{distance:.0f} km", color=INK, fontsize=11)
    ax.add_patch(Circle((0, 0), 6, fc=ORANGE, ec="white", lw=1.5, zorder=5))
    ax.text(0, -15, "balloon", color=ORANGE, fontsize=11, ha="center")
    ax.set_title("from above", fontsize=11, color=MUTED)
    tiles = [("altitude", f"{here / (L - 1):.2f}", "0 = bottom of the band, 1 = top"),
             ("sin of heading", f"{np.sin(np.radians(bearing)):.2f}", "which way the station is"),
             ("cos of heading", f"{np.cos(np.radians(bearing)):.2f}", "(two numbers, so 359° and 1° are close)"),
             ("distance", f"{distance / (distance + 250):.2f}", "d ÷ (d + 250 km): 0 at the station, → 1 far away"),
             ("last action: up", "1", "what it did 3 minutes ago,"), ("last action: stay", "0", "as three on/off numbers"), ("last action: down", "0", "")]
    for k, (name, value, hint) in enumerate(tiles):
        y = 0.435 - 0.053 * k
        fig.patches.append(FancyBboxPatch((0.03, y), 0.115, 0.042, boxstyle="round,pad=0.003", transform=fig.transFigure, fc="#dbe8fb", ec="none"))
        fig.text(0.037, y + 0.021, name, fontsize=10.5, color=INK, va="center")
        fig.text(0.141, y + 0.021, value, fontsize=13, color=BLUE, va="center", ha="right", fontweight="bold", family="monospace")
        fig.text(0.152, y + 0.021, hint, fontsize=9, color=MUTED, va="center")

    # --- B. the air column and the 35 slots, row for row ----------------------------------------------------------
    fig.text(0.37, 0.865, "②  the wind column: 35 slots × 3 numbers = 105", fontsize=16, fontweight="bold", color=ORANGE)
    rows = 2 * L - 1
    y0, height = 0.06, 0.765
    row = height / rows
    ax = fig.add_axes([0.37, y0, 0.27, height])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.5, rows - 0.5)
    ax.axis("off")
    first = (L - 1) - here  # the slot the bottom level lands in
    ax.add_patch(Rectangle((0.2, first - 0.5), 5.4, L, fc="#eef3f8", ec="#c8ccd1", lw=1))
    ax.text(2.9, first + L - 0.2, "the air above and below the balloon\n(18 levels, 14.3 to 20.2 km)", fontsize=10, color=MUTED, ha="center", va="bottom", linespacing=1.4)
    for i in range(L):
        y = first + i
        a_ = 1 - 0.55 * sd[i]
        colour = plt.cm.RdYlGn_r(angle[i])
        dx, dy = np.sin(np.radians(toward[i])), np.cos(np.radians(toward[i]))
        length = 0.25 + speed[i] / 14
        ax.add_patch(FancyArrowPatch((3.4 - dx * length / 2, y - dy * 0.3), (3.4 + dx * length / 2, y + dy * 0.3), arrowstyle="-|>", mutation_scale=11,
                                     color=colour, lw=2.8, alpha=a_))
        ax.text(0.35, y, f"{levels[i]:.1f} km", fontsize=8, color=MUTED, va="center")
        ax.text(5.45, y, f"{speed[i]:.0f} m/s", fontsize=8, color=MUTED, va="center", ha="right")
    ax.plot(1.9, L - 1, "o", color=ORANGE, ms=13, mec="white", mew=1.2, zorder=5)
    ax.annotate("", (9.9, L - 1), (5.7, L - 1), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
    ax.text(7.8, L - 0.45, "slot 18 is always\nmy own level", fontsize=10, color=ORANGE, ha="center", va="bottom", fontweight="bold", linespacing=1.3)
    ax.text(2.9, first - 1.2, "arrow = the corrected wind at that level (map view, north up)\ngreen = blows toward the station, red = away\nfaded = uncertain",
            fontsize=9.5, color=INK, ha="center", va="top", linespacing=1.5)

    table = fig.add_axes([0.645, y0, 0.19, height])
    table.set_facecolor(BG)
    table.set_xlim(0, 3)
    table.set_ylim(-0.5, rows - 0.5)
    table.axis("off")
    for j, name in enumerate(("uncertainty", "angle to\nstation", "speed")):
        table.text(j + 0.5, rows - 0.3, name, fontsize=10.5, color=INK, ha="center", va="bottom", fontweight="bold", linespacing=1.2)
    for s in range(rows):
        i = s - first
        real = 0 <= i < L
        values = (sd[i], angle[i], speed[i] / (speed[i] + 30)) if real else (0.0, 1.0, 1.0)
        shades = (plt.cm.Greys(0.12 + 0.55 * values[0]), plt.cm.RdYlGn_r(values[1]), plt.cm.Blues(0.15 + 0.9 * values[2])) if real else ("#ececec",) * 3
        for j in range(3):
            table.add_patch(Rectangle((j + 0.03, s - 0.45), 0.94, 0.9, fc=shades[j], ec="none", alpha=0.95))
            table.text(j + 0.5, s, f"{values[j]:.2f}", fontsize=8.2, color=INK if real else MUTED, ha="center", va="center", family="monospace")
        if s in (0, rows - 1):
            table.text(-0.08, s, f"slot {s + 1}", fontsize=8.5, color=MUTED, ha="right", va="center")
    table.add_patch(Rectangle((0, L - 1 - 0.5), 3, 1, fc="none", ec=ORANGE, lw=2.5))
    pad_top = (first + L + rows - 1) / 2
    table.text(3.12, pad_top, "grey = outside the flight\nband (above or below):\nalways 0, 1, 1\n“certain, away, full speed”\n= nothing useful here", fontsize=9.5, color=MUTED, va="center", linespacing=1.45)

    # --- C. how to read the three numbers -------------------------------------------------------------------------
    x = 0.845
    fig.text(x, 0.62, "③  the three numbers", fontsize=14, fontweight="bold", color=INK)
    keys = [("uncertainty", "0 = sure (a recent reading nearby)\n1 = only the raw forecast", "belief's sd ÷ 5 m/s"),
            ("angle to station", "0 = blows straight at the station\n0.5 = sideways\n1 = straight away from it", "angle ÷ 180°"),
            ("speed", "0.09 = 3 m/s     0.25 = 10 m/s\n0.5 = 30 m/s", "s ÷ (s + 30 m/s)")]
    y = 0.575
    for name, meaning, formula in keys:
        fig.text(x, y, name, fontsize=11.5, color=INK, fontweight="bold", va="top")
        fig.text(x, y - 0.024, meaning, fontsize=9.5, color=INK, va="top", linespacing=1.45)
        lines = meaning.count("\n") + 1
        fig.text(x, y - 0.03 - 0.0195 * lines, formula, fontsize=9, color=MUTED, va="top", family="monospace")
        y -= 0.075 + 0.0195 * lines
    fig.patches.append(FancyBboxPatch((x - 0.005, 0.08), 0.15, 0.1, boxstyle="round,pad=0.006", transform=fig.transFigure, fc="#fdecea", ec="none"))
    fig.text(x + 0.002, 0.168, "Not in the observation", fontsize=11, color=RED, fontweight="bold", va="top")
    fig.text(x + 0.002, 0.142, "no map or wind elsewhere\nno clock (time left)\nno raw readings", fontsize=9.5, color=INK, va="top", linespacing=1.45)

    fig.text(0.03, 0.035, "7 + 35 × 3 = 112", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.03, 0.012, "BLE's version: 16 + 361 × 3 = 1,099 (181 pressure levels, plus power features we don't have)", fontsize=9.5, color=MUTED)
    fig.savefig(a.out, dpi=170)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
