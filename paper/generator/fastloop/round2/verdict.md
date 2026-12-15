
## Verdict (measured, 4 seeds each, 2021 validation; detectable gap ≈ 0.55 h)

Nothing beats b. Calibrated noise alone (**cal**, 13.32 h) ties b (13.42) and limited (13.43). It gains 1.17 h over
the old noise (a, 12.15), so the July-only gain carries to all three months and is larger. Neither add-on helps.
cal+size (12.92) and cal+b (13.05) fall 0.40 and 0.27 h below cal. Both are inside the noise, but both point down.
They also raise the 24-h change above ERA5 (8.4–9.3 vs 7.4 m/s in the first third). The drift is not what costs
hours: cal_early trails limited_early by 0.26 h and cal trails limited by 0.11 h, both inside the noise. No
candidate led the field by more than 0.55 h, so no follow-ups were run. **Recommendation: cal as the full 5-seed
arm.** It scores the same as b, and it fixes the generator itself, where b post-processes the output with
per-latitude ERA5 covariances. It also keeps the 24-h change near ERA5's (6.6 vs 7.4 m/s), where b inflates it
(9.5). If the main experiment wants the best-scoring weather regardless of mechanism, b and cal are
interchangeable on this evidence.

Method: [README](README.md). Rebuild the table and figure with
`python table2.py results2.json winds2.json ../results.json`, then append this file.
