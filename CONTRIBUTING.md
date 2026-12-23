# Contributing

```bash
pip install -e ".[dev]"
pytest -m fast        # about a minute
pytest -n 4           # everything
ruff check .
```

- **The reference missions are frozen.** Their launches, scores and published policies must not change.
  `tests/golden.json` and `tests/information_golden.json` record them; do not edit those files. A new behaviour is a
  new setting whose default keeps the old one.
- **Choose nothing on `test2022`.** Pick checkpoints and settings on `valid2021`.
- A new setting goes in the mission's configuration (`balloongym/tasks.py` or `balloongym/missions.py`) and in the
  category table of `balloongym/config.py`. Add a test.
- Mark a test `fast` if it takes under a few seconds.
