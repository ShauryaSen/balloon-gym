"""Validation curves of fleet pilots on 2021 (never 2022), with steer and drift on the same launches.

    python scripts/transfer_fleet_curves.py --out ../paper/missions/fleet2_validation \
        --run "base=runs/fleet1/fleet-targets-pilot-limited-s1-987292" --run "drift=runs/fleet2/fleet-targets-pilot-drift-..." ...

Each --run is LABEL=RUN_FOLDER (repeat a label for its other seeds). Writes OUT.json (the curves and references, enough to
redraw), OUT.pdf and OUT.png. --from OUT.json redraws from that file alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
STYLES = ["-", "--", ":"]  # seeds


def collect(runs: list[str]) -> dict:
    data = {}
    for item in runs:
        label, _, folder = item.partition("=")
        folder = Path(folder)
        manifest = json.loads((folder / "manifest.json").read_text())
        headline, task = manifest["headline"], manifest["task"]
        curve = [json.loads(line) for line in (folder / "curve.jsonl").open()]
        points = [(r["iteration"], r[f"validation_{headline}"]) for r in curve if f"validation_{headline}" in r]
        valid = json.loads((folder / "validation.json").read_text()) if (folder / "validation.json").exists() else None
        entry = data.setdefault(task, {"headline": headline, "runs": [], "reference": {}})
        entry["runs"].append({"label": label, "seed": manifest["seed"], "run": folder.name, "points": points,
                              "best": valid["mean"]["learned_best"][headline] if valid else None})
        if valid:
            for name in ("steer", "drift"):
                entry["reference"].setdefault(name, valid["mean"][name][headline])
    return data


def draw(data: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = [t for t in ("targets", "area") if t in data]
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 3.6), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        entry = data[task]
        labels = list(dict.fromkeys(r["label"] for r in entry["runs"]))
        seen = {}
        for r in entry["runs"]:
            i = labels.index(r["label"])
            k = seen.setdefault(r["label"], 0)
            seen[r["label"]] += 1
            x, y = zip(*r["points"])
            ax.plot(x, y, color=COLORS[i % len(COLORS)], ls=STYLES[k % len(STYLES)], lw=1.6,
                    label=r["label"] if k == 0 else None)
        for name, value in entry["reference"].items():
            ax.axhline(value, color="#666666", lw=1.0, ls="-" if name == "steer" else ":")
            ax.text(max(r["points"][-1][0] for r in entry["runs"]), value, f" {name} {value:.3f}", color="#666666", va="center",
                    ha="left", fontsize=8)
        ax.set_title({"targets": "targeted observation", "area": "area coverage"}[task], fontsize=10, loc="left")
        ax.set_xlabel("PPO iteration (64 fleet episodes each)")
        ax.set_ylabel(f"2021 validation {entry['headline'].replace('_', ' ')}")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.text(0.01, 0.01, "Limited ERA5 training, 128 launches on ERA5 2021, policy mean action. Line style = seed.",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 0.94, 1))
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=160)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", default=[])
    p.add_argument("--from", dest="source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    data = json.loads(a.source.read_text()) if a.source else collect(a.run)
    if not a.source:
        a.out.with_suffix(".json").write_text(json.dumps(data, indent=1))
    draw(data, a.out)


if __name__ == "__main__":
    main()
