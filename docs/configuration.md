# Configuration, Provenance, and Paired Comparison

Every mission has a versioned `Config` object (`balloongym.config`) organizing all settings into five categories:
`mission`, `balloon`, `environment`, `information`, and `controller`, plus `evaluation` (`split`, `seeds`, `metric`).

```python
import balloongym as bg

ref = bg.reference("area_coverage")
two = bg.config("area_coverage", n_balloons=2)   # or ref.replace(balloon={"n_balloons": 2})

assert ref.label == "reference"
assert two.label == "custom"
print("diff:", two.diff(ref))
```

## Labels and Reference Rules

- A configuration has `label == "reference"` when every condition matches `config.REFERENCE_VERSION` and `split` is
  `"test2022"` or `"valid2021"` with its full seed list (`seeds=None`).
- Any changed mission, balloon, environment, information, or controller setting (other than planner-internal recipe
  fields in `config.RECIPE` that do not change what learned policies see), a subset of launches, or custom weather sets
  `label == "custom"`.
- Both `Config.save(path)` and `bg.evaluate(..., out=path)` write JSON that `bg.Config.load(path)` reads back to
  replay the exact configuration.

## Provenance and Paired Comparison

`bg.evaluate`, `bg.evaluate_split`, and `bg.evaluate_config` record provenance when passed `out="run.json"`:
resolved settings, label, record SHA-256 hashes, per-launch coordinates/times/scores, and policy weight hashes.

`bg.compare(a, b)` computes the paired difference (`a - b`) launch by launch with a 95% bootstrap confidence interval,
and refuses runs whose launches differ:

```python
import balloongym as bg

wind = bg.synthetic(hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)
task = bg.task("area_coverage", episode_hours=12.0)

steer = bg.evaluate(task, wind, "greedy_steering", seeds=4)
drift = bg.evaluate(task, wind, "drift", seeds=4)
diff = bg.compare(steer, drift)
print(f"greedy_steering - drift: {diff['mean']:+.4f} [{diff['low']:+.4f}, {diff['high']:+.4f}] (n={diff['n']})")
```
