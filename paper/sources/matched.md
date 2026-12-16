# Matched forecast error: five training sources

Measured. Station keeping, hours within 50 km per 48 h flight (TWR50 × 48). Each source: 324 local patches (21 × 21 nodes over ±500 km, 18 levels, 6 h, 48 h) with the same stored forecast error; generated and ERA5 patches share window index, start frame and centre per patch (BLE has no dates). Setup C QR-DQN, 40M transitions, seeds 1–5. 2021: best validation checkpoint on 128 ERA5 2021 launches (the checkpoint scored; biased upward). 2022: that checkpoint on 384 ERA5 2022 launches, σ 3.2 m/s, scored once. Rule and design: `paper/EXPERIMENTS.md` (matched2), `v2/MATCHED.md`. Built by `matched.py` from `matched.json`.

| Training source | Year | s1 | s2 | s3 | s4 | s5 | Mean | SD |
|---|---|---|---|---|---|---|---|---|
| BLE generator | 2021 val | 14.03 | 13.93 | 13.96 | 14.21 | 13.81 | **13.99** | 0.15 |
| BLE generator | 2022 test | 11.65 | 11.65 | 11.55 | 11.49 | 10.97 | **11.46** | 0.28 |
| cBottle calibrated (ours) | 2021 val | 13.56 | 14.15 | 13.93 | 13.67 | 12.98 | **13.66** | 0.44 |
| cBottle calibrated (ours) | 2022 test | 11.17 | 11.07 | 10.88 | 10.94 | 10.71 | **10.96** | 0.17 |
| cBottle original | 2021 val | 8.73 | 9.17 | 9.43 | 9.01 | 8.85 | **9.04** | 0.28 |
| cBottle original | 2022 test | 7.08 | 7.99 | 7.51 | 7.14 | 7.42 | **7.43** | 0.36 |
| Fitted random wind | 2021 val | 13.61 | 13.50 | 13.35 | 14.05 | 13.38 | **13.58** | 0.28 |
| Fitted random wind | 2022 test | 11.21 | 11.50 | 11.04 | 11.21 | 10.98 | **11.19** | 0.20 |
| ERA5 2019 (reference) | 2021 val | 13.88 | 14.39 | 14.13 | 14.50 | 13.98 | **14.18** | 0.26 |
| ERA5 2019 (reference) | 2022 test | 11.72 | 11.24 | 11.40 | 10.67 | 11.43 | **11.29** | 0.39 |
| Drift (no control) | 2022 test | | | | | | 2.72 | |

## Build checks (measured, from the matched2 build; BLE and ERA5 arrays bit-identical to matched1)

| Training source | Mean speed, m/s | Level-to-level diff. RMS, m/s | 6 h change RMS, m/s | Holding altitude exits box | Box exits in training (mean of 5 seeds) | Exits / episode ends |
|---|---|---|---|---|---|---|
| BLE generator | 7.21 | 1.40 | 0.76 | 65% | 7,352 | 0.17 |
| cBottle calibrated (ours) | 9.74 | 1.95 | 2.86 | 82% | 26,613 | 0.48 |
| cBottle original | 9.70 | 0.49 | 2.14 | 79% | 40,530 | 0.62 |
| Fitted random wind | 9.08 | 2.15 | 3.33 | 80% | 11,890 | 0.26 |
| ERA5 2019 (reference) | 9.83 | 2.22 | 2.76 | 83% | 17,011 | 0.34 |

Shared forecast error: 3.208 m/s RMS per component, hash `c5ff67d0…` (matched1's).

## Verdict (pre-written rule: beats only if the 2022 mean difference exceeds the larger seed SD)

1. cBottle calibrated is beaten by BLE on 2022: 10.96 vs 11.46 h, -0.51 h against a threshold of 0.28 h.
2. Reference: BLE is comparable to ERA5 (+0.17, threshold 0.39); cBottle calibrated is comparable to ERA5 (-0.34, threshold 0.39).
3. cBottle calibrated is beaten by fitted random wind (-0.23, threshold 0.20); cBottle original is far below all (7.43 h).
4. Order by mean, 2021: ERA5 > BLE > calibrated > random wind > original; 2022: BLE > ERA5 > random wind > calibrated > original. Training box exits differ by source (table above), so a gap is not wind realism alone.
