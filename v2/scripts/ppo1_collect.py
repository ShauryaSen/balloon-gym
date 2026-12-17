"""Collect ppo1 runs (curves, configs, completion) into one JSON: python scripts/ppo1_collect.py runs > ppo1_runs.json
Per run: 2021 last-quarter mean (evaluations at >= 3/4 of the steps), best 2021 value, and the curve's validation points."""
import json
import sys
from pathlib import Path

out = {}
for run in sorted(Path(sys.argv[1]).iterdir()):
    curve_file = run / "curve.jsonl"
    if not curve_file.exists():
        continue
    rows = [json.loads(line) for line in curve_file.read_text().splitlines() if line.strip()]
    manifest = json.loads((run / "manifest.json").read_text())
    steps = manifest["steps"]
    evals = [(r["vector_steps"], r["validation_twr50"]) for r in rows if "validation_twr50" in r]
    last = [v for s, v in evals if s >= 0.75 * steps]
    trained = json.loads((run / "trained.json").read_text()) if (run / "trained.json").exists() else None
    resumes = (run / "resumes.jsonl").read_text().count("\n") if (run / "resumes.jsonl").exists() else 0
    out[run.name] = {"source": manifest["source"], "seed": manifest["seed"], "config": manifest["config"], "steps": steps,
                     "done": rows[-1]["vector_steps"] if rows else 0, "finished": trained is not None, "resumes": resumes,
                     "device": manifest["device"], "minutes": rows[-1]["minutes"] if rows else None,
                     "last_quarter_h": 48 * sum(last) / len(last) if last and trained else None,
                     "best_h": 48 * max(v for _, v in evals) if evals else None,
                     "curve_h": [(s, round(48 * v, 3)) for s, v in evals],
                     "final_entropy": rows[-1].get("entropy") if rows else None}
json.dump(out, sys.stdout, indent=1)
