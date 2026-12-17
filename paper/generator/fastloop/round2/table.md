| Candidate | Seeds 1-4 (h) | Mean | SD | − limited | − a | Round |
|---|---|---|---|---|---|---|
| limited (ERA5 2019) | 13.68, 13.51, 13.00, 13.54 | 13.43 | 0.30 | +0.00 | +1.29 | 1 |
| a (tuned) | 11.72, 12.46, 12.31, 12.10 | 12.15 | 0.32 | -1.29 | +0.00 | 1 |
| b (recoloured) | 13.71, 13.46, 13.34, 13.19 | 13.42 | 0.22 | -0.01 | +1.28 | 1 |
| cal | 12.89, 13.42, 13.60, 13.38 | 13.32 | 0.31 | -0.11 | +1.17 | 2 |
| cal+size | 12.70, 13.41, 12.54, 13.03 | 12.92 | 0.38 | -0.51 | +0.77 | 2 |
| cal+b | 13.12, 13.11, 13.36, 12.59 | 13.05 | 0.32 | -0.39 | +0.90 | 2 |
| limited_early | 13.82, 13.18, 12.98, 13.26 | 13.31 | 0.36 | -0.12 | +1.16 | 2 |
| cal_early | 12.96, 12.88, 13.30, 13.05 | 13.05 | 0.18 | -0.26 (vs limited_early) | +0.90 | 2 |

Wind statistics, launch band |lat| ≤ 10°, mean of Jan/Apr/Jul 2019 files; first third = 0–78 h, last third = 162–240 h (early files hold 0–90 h only). 24-h change = RMS vector change (segments.py definition, not round-1's mean |ΔV|).

| Candidate | Opposing % first / last | u lag 1/3/5 first | u lag 1/3/5 last | v lag 1/3/5 first | v lag 1/3/5 last | 24-h change m/s first / last |
|---|---|---|---|---|---|---|
| limited (ERA5 2019) | 71.2 / 69.4 | .95/.65/.37 | .95/.67/.41 | .90/.37/.02 | .90/.38/.03 | 7.41 / 7.21 |
| a (tuned) | 41.8 / 29.7 | .96/.88/.81 | .97/.91/.87 | .92/.79/.70 | .91/.77/.65 | 6.75 / 5.86 |
| b (recoloured) | 70.7 / 58.2 | .95/.65/.35 | .95/.67/.40 | .90/.37/.02 | .89/.35/-.04 | 9.45 / 8.34 |
| cal | 66.9 / 46.6 | .95/.70/.43 | .97/.80/.66 | .90/.36/-.02 | .90/.38/.00 | 6.64 / 5.91 |
| cal+size | 71.9 / 53.5 | .95/.69/.42 | .97/.80/.65 | .90/.36/-.02 | .90/.38/.00 | 8.40 / 7.47 |
| cal+b | 77.3 / 57.4 | .94/.62/.27 | .95/.71/.48 | .89/.35/-.02 | .90/.36/-.02 | 9.33 / 8.34 |
| limited_early | 71.2 / — | .95/.65/.37 | — | .90/.37/.02 | — | 7.41 / — |
| cal_early | 66.9 / — | .95/.70/.43 | — | .90/.36/-.02 | — | 6.64 / — |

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
