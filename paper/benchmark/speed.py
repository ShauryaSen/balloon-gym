"""Rebuild the tables in speed.md and the figure speed.png from speed.json.

    python paper/benchmark/speed.py          # rewrites the block between the TABLES markers in speed.md, and speed.png

Every number comes from speed.json, which holds the measured values copied from the cluster outputs listed in it.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
D = json.loads((HERE / "speed.json").read_text())
BEGIN, END = "<!-- TABLES BEGIN (speed.py writes this block) -->", "<!-- TABLES END -->"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f(x, nd=0):
    return f"{x:,.{nd}f}"


def tables() -> str:
    s = []
    hw = D["hardware"]
    s.append("### Hardware and versions\n")
    s.append(table(["", "value"], [[k, v] for k, v in hw.items()] + [[k, v] for k, v in D["versions"].items()]))

    s.append("\n\n### 1 · Installing BLE as shipped (commit 72082fe, Python 3.9)\n")
    s.append(table(["attempt", "job", "what", "result", "time", "status"],
                   [[a["attempt"], a["job"], a["what"], a["result"], a["time"], "measured"] for a in D["ble_install"]]))

    s.append("\n\n### 2a · BLE on one CPU core: reset and step (default generative wind, default env)\n")
    b = D["ble_speed"]
    rows = [["env reset (median of 20)", f"{b['reset_median_s'] * 1000:,.0f} ms", f"first reset {b['first_reset_s']:.1f} s", "measured"]]
    for name, a in b["agents"].items():
        rows.append([f"steps/s, `{name}` agent (env + agent)", f(a["steps_per_s_median"], 1),
                     f"env alone {f(a['env_steps_per_s_median'], 1)} steps/s; median of {a['n_episodes']} episodes of 960 steps", "measured"])
    s.append(table(["quantity", "value", "note", "status"], rows))

    s.append("\n\n### 2b · BLE `small_eval` suite (100 seeds), one CPU core\n")
    s.append(table(["agent", "job", "wall time", "TWR50 (100 seeds)", "reference", "status"],
                   [[r["agent"], r["job"], r["wall"], f"{r['twr50_mean'] * 100:.2f} % ± {r['twr50_se'] * 100:.2f} (s.e.)", r["reference"], "measured"]
                    for r in D["ble_small"]]))

    s.append("\n\n### 2c · BLE's shipped trainer (`train.py --agent=quantile`, quantile.gin)\n")
    t = D["ble_train"]
    s.append(table(["quantity", "value", "status"], [[r[0], r[1], r[2] if len(r) > 2 else "measured"] for r in t["rows"]]))

    s.append("\n\n### 3a · BalloonGym station keeping, ERA5 2021-01 record, one CPU core\n")
    g = D["bg_single"]
    s.append(table(["quantity", "value", "status"], [
        ["env reset (Gymnasium, median of 20)", f"{g['reset_median_s'] * 1000:.2f} ms", "measured"],
        ["steps/s, Gymnasium `env.step`, random actions", f(g["gym_steps_per_s_median"]), "measured"],
        ["steps/s, `StationEnv` jitted, one episode per `lax.scan`, random actions", f(g["scan_steps_per_s_median"]), "measured"],
        ["first `env.reset` + first `env.step` (compile)", f"{g['first_reset_s']:.1f} s + {g['first_step_s']:.1f} s", "measured"],
        ["`lax.scan` episode compile", f"{g['scan_compile_s']:.1f} s", "measured"],
    ]))

    s.append("\n\n### 3b · BalloonGym `StationEnv` vmapped on one GPU, random actions, 960-step episodes\n")
    bb = D["bg_batched"]
    s.append(table(["balloons", "steps/s", "episode wall time (median of 5)", "compile + first call", "status"],
                   [[f(r["balloons"]), f(r["steps_per_s_median"]), f"{r['episode_median_s']:.3f} s", f"{r['compile_plus_first_s']:.1f} s", "measured"]
                    for r in bb["rows"]]))

    s.append("\n\n### 3c · BalloonGym setup C training (QR-DQN, 128 balloons, 40M transitions), existing runs\n")
    s.append(table(["runs", "GPU", "wall time to 40M (median, range)", "transitions/s (median)", "source", "status"],
                   [[r["runs"], r["gpu"], r["wall"], f(r["tps"]), r["source"], "measured"] for r in D["bg_train"]]))

    s.append("\n\n### 3d · Scoring the 384-launch 2022 test, existing jobs (timing only)\n")
    s.append(table(["jobs", "what", "wall time", "hardware", "status"],
                   [[r["jobs"], r["what"], r["wall"], r["hardware"], "measured"] for r in D["bg_score"]]))

    s.append("\n\n### 4 · Usability\n")
    s.append(table(["", "BLE (72082fe)", "BalloonGym (v2)", "status"], [[r[0], r[1], r[2], r[3]] for r in D["usability"]]))
    return "\n".join(s) + "\n"


def figure():
    b, g, bb = D["ble_speed"], D["bg_single"], D["bg_batched"]["rows"]
    bars = [(f"BLE\n1 core\n{name}", a["steps_per_s_median"], "#9b9b9b") for name, a in b["agents"].items()]
    bars += [("BalloonGym\n1 core\nGymnasium", g["gym_steps_per_s_median"], "#7fa7d9"),
             ("BalloonGym\n1 core\njitted scan", g["scan_steps_per_s_median"], "#3f78c4")]
    bars += [(f"BalloonGym\n1 GPU\n{r['balloons']:,} balloons", r["steps_per_s_median"], "#1f4e9c") for r in bb]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = range(len(bars))
    ax.bar(x, [v for _, v, _ in bars], color=[c for _, _, c in bars])
    for i, (_, v, _) in enumerate(bars):
        ax.text(i, v * 1.15, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(10, max(v for _, v, _ in bars) * 8)
    ax.set_xticks(list(x), [n for n, _, _ in bars], fontsize=7, rotation=0)
    ax.set_ylabel("environment steps per second (log)")
    ax.set_title("Station keeping, 3-min steps: BLE as shipped vs BalloonGym, same node (measured)", fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "speed.png", dpi=200)


if __name__ == "__main__":
    md = HERE / "speed.md"
    text = md.read_text()
    a, b = text.index(BEGIN) + len(BEGIN), text.index(END)
    md.write_text(text[:a] + "\n\n" + tables() + "\n" + text[b:])
    figure()
