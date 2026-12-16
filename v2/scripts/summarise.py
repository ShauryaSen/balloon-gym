"""Turn a run's rows into the benchmark's tables and the policies' training curves.

    python scripts/summarise.py runs/2026-12-03

Writes into runs/<stamp>/summary/:
    rows.jsonl    every row of the run in one file (the one to commit)
    table.md      per setting and task: each controller's mean, IQM and 95% interval of its value, the task's own
                  score, and the normalized score (agent - coast) / (MPC - coast) on the same launches
    curves.png    every policy's training curve (look at these before reading anything into a ranking)
and prints table.md.

value: time within 50 km (TWR50) for station keeping, minus the summed cost (km) for the fleet tasks; higher is
better. A learned controller's row pools its policy seeds; the per-seed means are listed beside it. The
forecast-shift setting and the ablations are scored against the control setting's coast and MPC (the same test
launches), the forecast-shift policies at their own forecast error against small_error's, and the 60 min step
ablation against step60's (BASE).
"""

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from balloongym.benchmark import summary  # noqa: E402

BASE = {"forecast_shift": "control", "small_error_shift": "small_error", "ablation_step60": "step60"}
"""Settings of learned rows only, scored against another setting's coast and MPC (the same launches); any other
setting without references of its own falls back to the control setting's"""
ORDER = ("coast", "greedy", "fixed_plan", "mpc_blind", "mpc", "mpc_truth", "hindsight", "ppo", "ppo_tuned", "qrdqn")


def read(run: Path) -> list[dict]:
    rows = []
    for f in sorted((run / "rows").glob("*.jsonl")):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return rows


def label(row: dict) -> str:
    """The controller, with a fleet's cooperation mode when it is not the default (shared belief, joint planning)"""
    mode = [w for w, default in ((row.get("sharing", "shared"), "shared"), (row.get("planning", "joint"), "joint")) if w != default]
    if not mode:
        return row["controller"]
    sharing, planning = row.get("sharing", "shared"), row.get("planning", "joint")
    return f"{row['controller']} ({sharing} belief, {'joint' if planning == 'joint' else 'own'} planning)"


def policy_seed(row: dict) -> str:
    return Path(row["params"]).stem if row.get("params") and row["params"].endswith(".pkl") else Path(row.get("params") or "").parent.name


def table(rows: list[dict]) -> str:
    by = defaultdict(list)
    for r in rows:
        by[(r["setting"], r["task"], r["n_balloons"])].append(r)
    reference = {k: v for k, v in by.items()}
    lines = []
    for (setting, task, n), members in sorted(by.items()):
        refs = reference.get((BASE.get(setting, setting), task, n), [])
        if not any(label(r) == "coast" for r in refs):  # a setting of learned rows only: the control setting's references
            refs = reference.get(("control", task, n), [])
        floor = {r["seed"]: r["value"] for r in refs if label(r) == "coast"}
        mpc = {r["seed"]: r["value"] for r in refs if label(r) == "mpc"}
        station = task == "station_keeping"
        escape = task == "max_distance"  # its value is the distance itself, higher better
        lines += [f"\n### {setting}: {task}" + (f", {n} balloons" if n > 1 else ""),
                  f"split {members[0]['split']}, forecast error {members[0]['sigma']:g} m/s" if not station else f"split {members[0]['split']}",
                  "",
                  "| controller | launches | " + ("TWR50 mean | IQM | 95% interval" if station else
                                                   "summed distance from launch (km) mean | IQM | 95% interval" if escape else
                                                   "cost (km) mean | IQM | 95% interval")
                  + " | task score | normalized | per policy seed |",
                  "|---|---|---|---|---|---|---|---|"]
        controllers = defaultdict(list)
        for r in members:
            controllers[label(r)].append(r)
        for name in sorted(controllers, key=lambda c: (ORDER.index(c.split(" ")[0]) if c.split(" ")[0] in ORDER else 99, c)):
            rs = controllers[name]
            values = np.array([r["value"] for r in rs])
            s = summary(values)
            sign = 1.0 if station or escape else -1.0  # cost in km for reach and waypoints
            lo, hi = sorted((sign * s["low"], sign * s["high"]))
            shown = f"{sign * s['mean']:,.3f} | {sign * s['iqm']:,.3f} | {lo:,.3f} to {hi:,.3f}" if station else \
                f"{sign * s['mean']:,.0f} | {sign * s['iqm']:,.0f} | {lo:,.0f} to {hi:,.0f}"
            score = np.mean([r["score"] for r in rs])
            normalized = ""
            common = [r for r in rs if r["seed"] in floor and r["seed"] in mpc]
            if common:
                a = np.mean([r["value"] for r in common])
                f = np.mean([floor[r["seed"]] for r in common])
                m = np.mean([mpc[r["seed"]] for r in common])
                normalized = f"{(a - f) / (m - f):.2f}" if abs(m - f) > 1e-9 else "n/a"
            seeds = defaultdict(list)
            for r in rs:
                if r.get("params"):
                    seeds[policy_seed(r)].append(r["value"])
            per_seed = ", ".join(f"{sign * np.mean(v):,.3f}" if station else f"{sign * np.mean(v):,.0f}" for _, v in sorted(seeds.items()))
            lines.append(f"| {name} | {len(rs)} | {shown} | {score:.3f} | {normalized} | {per_seed} |")
    return "\n".join(lines)


def curves(run: Path, out: Path) -> int:
    ppo = sorted((run / "policies").glob("*.pkl"))
    qr = sorted((run / "policies").glob("*/curve.jsonl"))
    if not ppo and not qr:
        return 0
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted({p.stem.rsplit("-seed", 1)[0] for p in ppo} | {p.parent.name.rsplit("-seed", 1)[0] for p in qr})
    fig, axes = plt.subplots(len(names), 1, figsize=(6, 2.2 * len(names)), squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        for p in ppo:
            if p.stem.rsplit("-seed", 1)[0] == name:
                with open(p, "rb") as f:
                    curve = pickle.load(f)["curve"]
                ax.plot([c["episodes"] for c in curve], [c["cost_km"] for c in curve], lw=1, label=p.stem.rsplit("-", 1)[1])
                ax.set_ylabel("cost (km)")
        for p in qr:
            if p.parent.name.rsplit("-seed", 1)[0] == name:
                rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
                rows = [r for r in rows if "validation_twr50" in r]
                ax.plot([r["transitions"] for r in rows], [r["validation_twr50"] for r in rows], lw=1, label=p.parent.name.rsplit("-", 1)[1])
                ax.set_ylabel("validation TWR50")
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=6, frameon=False)
    axes[-1, 0].set_xlabel("episodes (PPO) / transitions (QR-DQN)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return len(ppo) + len(qr)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    run = Path(sys.argv[1])
    out = run / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows = read(run)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = f"# {run.name}\n\n{len(rows)} rows from {len(list((run / 'rows').glob('*.jsonl')))} jobs\n" + table(rows)
    (out / "table.md").write_text(text + "\n")
    n = curves(run, out / "curves.png")
    print(text)
    print(f"\n{n} training curves in {out / 'curves.png'}" if n else "\nno policies yet")


if __name__ == "__main__":
    main()
