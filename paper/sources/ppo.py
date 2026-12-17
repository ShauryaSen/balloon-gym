"""PPO as a second learner (ledger "Second learner: PPO", ppo1): the station-keeping table's core arms under PPO, next
to QR-DQN setup C.

  # on Unicorn (plain python3): 2021 curves and 2022 rows of the ppo1 runs
  ssh unicorn 'python3 - extract /share/dean/sps252/balloongym-transfer/ppo1' < ppo.py > ppo.json
  # locally: QR-DQN numbers come from v2_test_summary.json (built by v2_test.py)
  python3 ppo.py report ppo.json v2_test_summary.json        # writes ppo.md and ppo.png

2021: hours within 50 km of 48 on the 128 ERA5 2021 validation launches, the mean of the evaluations in the last quarter
of training (30M-40M transitions), as v2_validation.md. 2022: the 384 ERA5 2022 test launches, each seed's
params_best.npz (best 2021 evaluation) scored once. Mean and sample SD over 5 seeds. Historical weather, not real flight.
"""
import json
import statistics
import sys
from pathlib import Path

ARMS = [("limited", "ERA5 limited (3 windows)"), ("original", "cBottle original (3)"),
        ("cbottle_calibrated_24", "cBottle calibrated (24)"), ("gp_fitted_24", "Fitted random wind (24)"),
        ("era5_1y", "ERA5 1 y (24)")]
SEEDS = [1, 2, 3, 4, 5]
# Written after the 2022 scores were read; the verdict above is computed by the pre-registered rule.
NOTES = [
    "## Notes (written after reading the scores)",
    "",
    "- The rule's verdict is computed above. Two pairs fall outside the rule because QR-DQN's own gap is inside its seed",
    "  spread, and PPO reverses both: ERA5 limited vs ERA5 1 y, and calibrated cBottle (24) vs fitted random wind (24).",
    "  The second is the paper's generator pair. QR-DQN puts calibrated cBottle 0.46 h ahead on 2022 (exactly its",
    "  threshold). PPO puts it 0.24 h behind on 2022 (inside PPO's SD 0.32) and 0.34 h behind on 2021 (outside PPO's SD",
    "  0.23). Under two learners the defensible statement is \"comparable to fitted random wind\", not \"ahead of it\".",
    "- PPO narrows original cBottle's deficit (2022: 8.57 vs QR-DQN 7.45 h) but it stays last by more than 2.5 h.",
    "- ERA5 arms: PPO and QR-DQN agree within about 0.2 h on 2022 (limited 12.24 vs 12.14, 1 y 12.05 vs 12.26).",
    "- Learner design differs: PPO decides every 30 min (action held 10 steps, chosen in tuning; with per-step decisions",
    "  it stayed near drift early and reached 10.1 h at 6M), QR-DQN every 3 min with MarcoPolo exploration.",
    "- 2021 best-checkpoint values: PPO is 0.2-0.7 h below QR-DQN for limited, calibrated (24) and 1 y, and above it for",
    "  original and fitted random wind.",
]
STEPS = 312_500


def extract(root):
    root = Path(root)
    out = {"runs": {}, "test2022": {}, "drift2022": None}
    for run in sorted((root / "runs").glob("full-*")):
        rows = [json.loads(x) for x in (run / "curve.jsonl").read_text().splitlines() if x.strip()]
        evals = [(r["vector_steps"], r["validation_twr50"]) for r in rows if "validation_twr50" in r]
        trained = run / "trained.json"
        out["runs"][run.name] = {
            "finished": trained.exists(), "trained": json.loads(trained.read_text()) if trained.exists() else None,
            "resumes": (run / "resumes.jsonl").read_text().count("\n") if (run / "resumes.jsonl").exists() else 0,
            "curve_h": [(s, 48 * v) for s, v in evals],
            "minutes": rows[-1]["minutes"] if rows else None}
    for f in sorted((root / "scores").glob("*.jsonl")):
        per, coast = {}, []
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["policy"] == "coast":
                coast.append(r["ticks"])
            else:
                per.setdefault(r["policy"], []).append((r["month"], r["ticks"], r["n_moves"]))
        out["test2022"][f.stem] = per
        out["drift2022"] = coast if out["drift2022"] is None else out["drift2022"]
        if out["drift2022"] != coast:
            raise SystemExit("drift rows differ between score files")
    json.dump(out, sys.stdout)


def mean_sd(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else float("nan"))


def fmt(xs):
    m, s = mean_sd(xs)
    return f"{m:.2f} ± {s:.2f}"


def summarise(ppo):
    arms = {}
    for arm, _ in ARMS:
        runs = [ppo["runs"].get(f"full-{arm}-s{s}") for s in SEEDS]
        if not all(r and r["finished"] for r in runs):
            continue
        last = [statistics.mean(h for s, h in r["curve_h"] if s >= 0.75 * STEPS) for r in runs]
        best = [max(h for _, h in r["curve_h"]) for r in runs]
        rows = ppo["test2022"].get(arm)
        test = None
        if rows:
            test = []
            for s in SEEDS:
                launches = rows[f"{arm}-s{s}"]
                assert len(launches) == 384
                test.append(48 * sum(t / n for _, t, n in launches) / len(launches))
        arms[arm] = {"val2021": last, "val2021_scored": best, "test2022": test,
                     "resumes": sum(r["resumes"] for r in runs), "minutes": [r["minutes"] for r in runs]}
    return arms


def ordering_check(qr, pp, key):
    """Pairs whose QR-DQN gap exceeds the larger of the two arms' seed SDs, and whether PPO orders them the same way"""
    out = []
    names = [a for a, _ in ARMS if a in pp and pp[a][key]]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            qa, sa = mean_sd(qr[a][key]); qb, sb = mean_sd(qr[b][key])
            pa, _ = mean_sd(pp[a][key]); pb, _ = mean_sd(pp[b][key])
            if abs(qa - qb) > max(sa, sb):
                out.append({"pair": (a, b), "qr_gap": qa - qb, "threshold": max(sa, sb), "ppo_gap": pa - pb,
                            "same": (qa > qb) == (pa > pb)})
    return out


def report(ppo_path, qr_path):
    here = Path(__file__).parent
    ppo, qr = json.loads(Path(ppo_path).read_text()), json.loads(Path(qr_path).read_text())
    pp = summarise(ppo)
    lines = ["# PPO as a second learner: station keeping", "",
             "Measured. Hours within 50 km per 48-hour flight. QR-DQN = setup C (v2, [v2_test](v2_test.md)); PPO = the frozen",
             "ppo1 configuration (ledger \"Second learner: PPO\": repeat 10, lr 1e-3, entropy 0.03, tuned on `limited` 2021 only).",
             "Same environment, observation, reward, 128 balloons, launch tables (41,728 launches), 40M transitions, validation and",
             "test. 2021: 128 ERA5 2021 validation launches, mean of the last-quarter evaluations (30M-40M). 2021 best: the scored",
             "checkpoint's own 2021 value (best of ~63, biased upward). 2022: 384 ERA5 2022 test launches, `params_best.npz`, scored",
             "once. Mean ± sample SD over 5 seeds. Historical weather (ERA5), not real flight. Built by `ppo.py` from `ppo.json`.", "",
             "| Arm | QR-DQN 2021 | PPO 2021 | PPO 2021 seeds 1-5 | QR-DQN 2021 best | PPO 2021 best | QR-DQN 2022 | PPO 2022 | PPO 2022 seeds 1-5 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arm, label in ARMS:
        q = qr[arm]
        if arm not in pp:
            lines.append(f"| {label} | {fmt(q['val2021'])} | not run | | {fmt(q['val2021_scored'])} | | {fmt(q['test2022'])} | not run | |")
            continue
        p = pp[arm]
        t = fmt(p["test2022"]) if p["test2022"] else "not scored"
        ts = ", ".join(f"{x:.2f}" for x in p["test2022"]) if p["test2022"] else ""
        lines.append(f"| {label} | {fmt(q['val2021'])} | {fmt(p['val2021'])} | {', '.join(f'{x:.2f}' for x in p['val2021'])} | "
                     f"{fmt(q['val2021_scored'])} | {fmt(p['val2021_scored'])} | {fmt(q['test2022'])} | {t} | {ts} |")
    drift = ppo.get("drift2022")
    if drift:
        lines.append(f"| Drift (no control) | 3.49 | 3.49 | | | | {48 * sum(drift) / len(drift) / 960:.2f} | same rows | |")
    lines += ["", "## Reading (rule fixed in the ledger before any PPO 2022 score)", "",
              "The source ranking holds under PPO if the ordering of arm means on 2022 matches QR-DQN's for every pair whose",
              "QR-DQN gap exceeds the larger seed SD (of the two QR-DQN arms).", "",
              "| Pair | QR-DQN gap | Threshold | PPO gap | Same order |", "|---|---|---|---|---|"]
    checks = ordering_check(qr, pp, "test2022") if all(pp[a]["test2022"] for a in pp) else []
    for c in checks:
        a, b = c["pair"]
        lines.append(f"| {a} − {b} | {c['qr_gap']:+.2f} | {c['threshold']:.2f} | {c['ppo_gap']:+.2f} | {'yes' if c['same'] else '**no**'} |")
    if checks:
        held = all(c["same"] for c in checks)
        lines += ["", f"Verdict: the ranking **{'holds' if held else 'does not hold'}** under PPO "
                      f"({sum(c['same'] for c in checks)} of {len(checks)} qualifying pairs in the same order)."]
        lines += ["", "Pairs that do not qualify on 2022 (QR-DQN gap inside the threshold), descriptive only:", ""]
        names = [a for a, _ in ARMS]
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                if any(c["pair"] == (x, y) for c in checks):
                    continue
                qx, sx = mean_sd(qr[x]["test2022"]); qy, sy = mean_sd(qr[y]["test2022"])
                px, psx = mean_sd(pp[x]["test2022"]); py, psy = mean_sd(pp[y]["test2022"])
                lines.append(f"- {x} − {y}: QR-DQN {qx - qy:+.2f} (threshold {max(sx, sy):.2f}), PPO {px - py:+.2f} "
                             f"(larger PPO SD {max(psx, psy):.2f}), {'same order' if (qx > qy) == (px > py) else 'reversed'}")
    lines += ["", "Same check on 2021 (descriptive only):", ""]
    for c in ordering_check(qr, pp, "val2021"):
        a, b = c["pair"]
        lines.append(f"- {a} − {b}: QR-DQN {c['qr_gap']:+.2f} (threshold {c['threshold']:.2f}), PPO {c['ppo_gap']:+.2f}, "
                     f"{'same' if c['same'] else 'reversed'}")
    lines += ["", *NOTES]
    (here / "ppo.md").write_text("\n".join(lines) + "\n")
    plot(qr, pp, here / "ppo.png")


def plot(qr, pp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    colors = {"QR-DQN": "#4C72B0", "PPO": "#DD8452"}
    for ax, key, title in zip(axes, ("val2021", "test2022"), ("2021 validation (last quarter)", "2022 test (best-2021 checkpoint)")):
        for j, (name, src) in enumerate((("QR-DQN", qr), ("PPO", pp))):
            for i, (arm, _) in enumerate(ARMS):
                vals = src.get(arm, {}).get(key) if arm in src else None
                if not vals:
                    continue
                x = i + (j - 0.5) * 0.3
                m, s = mean_sd(vals)
                ax.errorbar(x, m, yerr=s, fmt="o", color=colors[name], capsize=3, label=name if i == 0 else None)
                ax.scatter([x] * len(vals), vals, s=8, color=colors[name], alpha=0.4)
        ax.set_xticks(range(len(ARMS)), ["ERA5\nlimited (3)", "cBottle\noriginal (3)", "cBottle\ncalibrated (24)",
                                          "Fitted random\nwind (24)", "ERA5\n1 y (24)"], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("hours within 50 km (of 48)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    {"extract": lambda: extract(sys.argv[2]), "report": lambda: report(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
