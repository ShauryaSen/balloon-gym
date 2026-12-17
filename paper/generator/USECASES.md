# Who could a wind generator help? (2026-12-15)

Labels: **[C]** cited (link opened 2026-12-15), **[M]** measured (our runs, see `paper/EXPERIMENTS.md`), **[A]** assumed or derived. No jobs were run for this note.

**Answer.** Most of the advantages a generator could in principle offer are either refuted by our measurements or unsupported by cBottle as published. Only two can be tested before Dec 21, and neither is likely to show that a generator beats real weather. (1) *Generator as a test set*: costs no GPU time and will probably work, but it shows the generator can stand in for real weather, not that it beats it. (2) *Generated forecast-error ensembles*: the only candidate that could show a real advantage, but it is a long shot (~17 GPU-h). If (2) fails, the honest claim is that "for this task a generator offers no advantage over a few windows of real weather."

## 1. What cBottle offers

| Capability | Verified? | Source and pointer |
|---|---|---|
| Conditioning | [C] Monthly SST, day of year, time of day, dataset label (ERA5 = 1, ICON = 0). No QBO index, initial state (image model) or forecast. | [paper v3](https://arxiv.org/html/2505.06474v3), §2/§5.1: "given monthly sea surface temperatures (SST), the day of year, data-set label, and the time of day"; [HF card](https://huggingface.co/nvidia/cbottle/blob/main/README.md) inputs list |
| Ensembles for the same conditions | [C] Yes. Samples are independent and "only share the same conditioning". | paper §3.2; Fig. 4 "24-member ensemble" |
| Channel infilling | [C] Demonstrated: radiation channels inferred from the other ERA5 channels. | paper §3.4 "Channel infilling"; Earth2Studio [CBottleInfill](https://nvidia.github.io/earth2studio/main/modules/models_dx/) |
| Video / temporal | [C] 12 frames at 6 h (3 days), HPX64. Can "predict future frames given initial states, or infill arbitrary temporal gaps". | paper App. A.9.1–A.9.2; [repo](https://github.com/NVlabs/cBottle) `inference_coarse_video.py` |
| Super-resolution | [C] 16×, HPX64 (~100 km) → HPX1024 (5–6 km; the paper gives both values), patch-based. It covers cBottle's own channels, not our 18 levels [A]. | paper Abstract, §5.2; [CBottleSR](https://nvidia.github.io/earth2studio/main/modules/generated/models/dx/CBottleSR/) |
| Guidance for chosen events | [C] Classifier guidance for tropical cyclones at user-chosen locations (cBottle-3d-tc). There is no guidance for stratospheric regimes. | paper §5.7, Fig. 3f |
| Vertical levels | [C] 1000, 850, 700, 500, 300, 200, 50, 10 hPa. Only 200 and 50 hPa bracket our 14–20 km band, which is why our fine-tune was needed. | paper Table 2 |
| Known weaknesses | [C] "long-term trend only half as big as observed"; NAM amplitude 20% too small; 1/3 fewer cyclones. | paper §3.2 |
| Training data | [C] ERA5 hourly 1980–2017 (2018 held out) and ICON. Our tuned band was trained on ERA5 2007–2019 [M]. | paper §5.3, App. A.2 |
| Sampling cost | [C] "∼1024 GPU-hours on the H100" for hourly samples 1940–2021, which works out to ≈5 s per sample [A]. Our fine-tune takes ~1.1 GPU-h per 10-day window [M]. | paper §3.2 |
| Licence | [C] Code is Apache-2.0. The weights conflict: HF says apache-2.0 and "commercial/non-commercial use", while NGC says "NVIDIA Software and Model Evaluation License … research and development only". | [repo](https://github.com/NVlabs/cBottle), HF card, [NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/earth-2/models/cbottle) |
| Download | [C] NGC package 10.49 GB compressed. The Earth2Studio example fetches 568 MB EMA checkpoints and a 454 MB SST file. Inference recommends 80 GB VRAM. Our fine-tune is 281.5 M params, ≈1.1 GB in fp32 [A]. | NGC page; [Earth2Studio example](https://nvidia.github.io/earth2studio/main/examples/07_misc/02_cbottle_generation/) |

For comparison, one ERA5 10-day tropical-band window (18 levels, 6-hourly) is 65 MB [M, local file size]. Three windows are ≈0.2 GB and the 312-window archive is ≈20 GB [A, derived]. ERA5's licence terms were not checked here [A].

## 2. Precedent: controllers trained on generated or modified winds

| Work | Training winds (one line) |
|---|---|
| Bellemare et al. 2020, [Nature](https://www.nature.com/articles/s41586-020-2939-8) ([pdf](https://gwern.net/doc/reinforcement-learning/model-free/2020-bellemare.pdf)) | ERA5 2005–2010, tropics, "modified with procedural noise … to generate an arbitrary number of scenarios and emulate forecasting errors" [C]. This is augmented reanalysis, not a learned generator. |
| Balloon Learning Environment ([blog](https://research.google/blog/the-balloon-learning-environment/), [repo](https://github.com/google/balloon-learning-environment), [TFDS](https://www.tensorflow.org/datasets/catalog/ble_wind_field)) | A VAE trained on ERA5, plus OpenSimplex noise. The stated motive is to avoid "copious amounts of historical wind data". The underlying field set is 79.5 GiB. No quantitative validation is published [C]. |
| Saunders et al. 2023, [arXiv 2303.01173](https://arxiv.org/abs/2303.01173) | ERA5 Nov 2022–Jan 2023 with simplex noise to emulate forecast error [C]. |
| Schuler et al. 2025, [arXiv 2502.05014](https://arxiv.org/abs/2502.05014) | "synthetic wind forecasts … generated from aggregated historical radiosonde data" are the truth, and ERA5 is the forecast. The motive is vertical resolution and realistic forecast deviations [C]. |
| [Electronics 14(1):204](https://www.mdpi.com/2079-9292/14/1/204), 2025 | The BLE VAE generator [C]. |
| Pasetsky et al. 2025, [arXiv 2511.07761](https://arxiv.org/abs/2511.07761) (MPC, with RL baselines) | BLE VAE forecast plus Simplex noise as truth: "BLE generates forecast winds … from a variational autoencoder" [C]. |
| [Springer ch. 978-981-96-9911-7_39](https://link.springer.com/chapter/10.1007/978-981-96-9911-7_39) | A physics-constrained latent diffusion model of stratospheric wind, motivated by RL. The page was behind a login and is **unverified** beyond the search abstract. |

We found no paper that trains a balloon controller on winds from a diffusion model or a foundation model. That rests on two searches and a Semantic Scholar scan of the Nature paper's citers, so it is not proof [A]. In this precedent the generators were used for three things: (a) **forecast error** (Loon, Saunders, Schuler), (b) **not shipping data** (BLE), and (c) **vertical resolution** (Schuler).

## 3. Candidate advantages, ranked

Score = strength of the claim if it works × chance it works / cost. Our fixed facts [M]: ERA5 gives 14.0–14.4 h whether training uses 3 or 312 windows. The scores are calibrated cBottle 13.3, fitted Gaussian 13.0, original cBottle 8.1. The seed SD is 0.37 h, and a 0.55 h gap is detectable with 4 seeds at 6M steps. The calibrated windows fade after ~3 days: the opposing share falls from 61% to 44% against ERA5's 71–74%.

| # | Candidate, and who would use it | Does cBottle support it? | Does our fine-tune support it today? | Smallest honest experiment | Verdict |
|---|---|---|---|---|---|
| 1 | **Generator as test set.** Someone who must evaluate a controller for a chosen month or SST state with no held-out reanalysis (counterfactual year, campaign planning, benchmark users without ERA5). | Yes: SST and date conditioning, ensembles [C]. | Yes: 24 calibrated windows already exist (30.5 GPU-h spent) [M]. | Score the existing v2 policies (non-cBottle arms, 5 seeds) on the 24 generated windows, launching in the first 3 days to avoid the fade. Compare the arm ranking and gaps with 2021 ERA5. **Success:** Spearman ≥ 0.8 across arms, and every gap larger than the seed SD on 2021 has the same sign. ~0 GPU-h (CPU scoring). | **Do.** High chance, near-zero cost. The claim is modest: a substitute, not a win. |
| 2 | **Forecast-uncertainty ensembles.** Operators whose controllers must handle forecast error, today modelled by procedural or Gaussian noise (Loon, BLE). | Video model conditions on initial frames [C]. Our band levels are untested [A]. | Not today. The chained 66-h blocks start unconditioned. Conditioning block 0 on an ERA5 frame is **unverified** [A]. | Gate: 4 continuations from ERA5 states for 3 windows (Jan/Apr/Jul 2019), one block each (~3 GPU-h). The 24 h spread from ERA5 must be within 0.5–2× the real persistence error (5.2 m/s [M]). Then train with ERA5 as forecast and continuations as truth, 4 seeds × 6M (~1.4 GPU-h), against the existing limited/σ = 3.2 arm (13.43 h). Full windows ≈13 GPU-h, ~17 GPU-h in total. **Success:** ≥ +0.55 h on 2021. | **Do if the gate passes.** This is the only real "advantage" claim, but the chance is low (~20% [A]). |
| 3 | **Chosen regimes** (QBO phase, low-opposing-wind "hard" windows) for stress tests or training. | No: QBO is not SST-forced, and no guidance exists for it [C]. Rejection sampling only [A]. | Only by rejection on 50 hPa zonal-mean u. | Not worth it. The ERA5 archive already spans both QBO phases and did not help on 2021 [M]. Real windows can be selected by phase for free. | **Skip.** |
| 4 | **Out-of-record climate** (warmer SST, future campaigns). | SST input yes. Out-of-range behaviour is unvalidated, and the trend is half the observed one [C]. | Yes in principle. | None that is honest: there is no ground truth to score against. | **Skip.** The claim is untestable. |
| 5 | **Small download, no licence hurdle** (BLE's motive). | No: model + SST ≈1 GB minimum, 10.5 GB package, 80 GB GPU, and research-only terms on NGC [C]. | Worse: our own checkpoint plus GPUs. | None needed. Three ERA5 windows (~0.2 GB) already saturate performance [M]. | **Skip.** Refuted on numbers. |
| 6 | **Finer resolution** (5 km SR, Schuler's vertical-resolution motive). | SR for cBottle's own channels only [C]. | No. It would need a band SR fine-tune (≥40 GPU-h [A]). | Not by Dec 21. | **Skip for now.** |
| 7 | **More data / more realisations of the same date.** | Yes [C]. | Yes. | Already answered: 3 → 312 ERA5 windows gives no gain [M]. | **Skip.** Refuted by our own data. |
| 8 | **Privacy / redistribution.** | ERA5 itself is public reanalysis [A]. The weight licence is stricter. | — | None. | **Skip.** |

## 4. Recommendation (at most two experiments; 2021 validation only, nothing selected on 2022)

1. **Run candidate 1** (CPU only). Frame the result as "generated weather ranks controllers like real weather" and do not claim a win. Pre-register the threshold and the first-3-days launch rule before scoring. Arms trained on cBottle are in-distribution on this test set, so report them separately.
2. **Run candidate 2's gate** (~3 GPU-h). First confirm that our fine-tune can condition block 0 on an ERA5 frame. Train only if the gate passes. Otherwise state that no generator advantage was found for single-balloon station keeping, and keep the generator as a test-set and counterfactual tool.
