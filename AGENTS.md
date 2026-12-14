# BalloonGym project instructions

- Reserve Codex for the main thread. Use Claude through T3 for delegated work. Give each worker exclusive file ownership, a narrow test and a compute budget. The main thread reviews the evidence.
- On this checkout, run `python3 .git/AGENT-USAGE.py` before allocating work or reporting usage. It reads local provider usage reports. Report the sample time, watch five-hour and weekly limits, and treat stale readings as unknown. Conserve Codex when ahead of a linear five-hour budget. Spend Claude capacity on useful work.
- Check the cluster queue and the [experiment ledger](paper/EXPERIMENTS.md) before launching jobs. Use lab compute first. No external spending without the user's applicable authorization.
- Develop the package under v2. Use the fraction of time within 50 km for station keeping. The other tasks are fleet area coverage and targeted observation. Point-to-point is on hold.
- The author writes the paper. Maintain the outline, reproducible figures, tables and evidence. Distinguish historical weather from real flight. Do not select training settings on 2022 results.
