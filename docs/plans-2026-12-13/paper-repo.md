# Paper and repo plan (2026-12-13)

Workstream: the paper draft and the public repo for the Dec 21 deliverable (draft to Yujin and Vinamr Dec 17).
Labels: **cited** (link checked today or in the RLC report), **measured** (our runs, file named), **assumed** (my
judgement, unverified).

## Decisions for Shaurya (recommendation first)

| # | Decision | Recommendation | Why |
|---|---|---|---|
| P1 | Headline | **Generator transfer is the headline; the fidelity results are Section 3, "what a wind source must get right", which motivates the generator.** | The spec's claim is transfer; the fidelity results are the only measured evidence today and explain why BLE's winds should transfer badly. The RLC report recommended a fidelity-only paper (framing A); this merges A into the spec's claim. |
| P2 | Scope of claims if the transfer runs are thin by Dec 17 | Draft every transfer claim as a placeholder sentence with the figure it needs; do not soften the fidelity claims to fill space. | RLJ rejects unsupported cover-page claims; no rebuttal (cited, [RLJ submit](https://rlj.org/submit)). |
| P3 | RL in the headline | **MPC-family planners carry the headline transfer result; QR-DQN is a second row if 10+ seeds land.** | Spec: controllers without training first. 5 seeds is a named error (cited, [Patterson et al.](https://arxiv.org/html/2304.01315v2)). |
| P4 | cBottle weights source | **Check where `~/cbottle-weights/cBottle-video` came from today.** If NGC, re-download from Hugging Face `nvidia/cbottle` (Apache-2.0), confirm the checkpoint hash matches, and cite that copy. | NGC v1.1/1.2 says the NVIDIA Software and Model Evaluation License governs; that licence bars distribution (s2.2) and disclosing evaluation results without NVIDIA's consent (s2.13) (cited, [NGC card](https://catalog.ngc.nvidia.com/orgs/nvidia/earth-2/models/cbottle/1.2), [licence](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-and-model-evaluation-license/)). The HF card says Apache-2.0 and lists cBottle-video (cited, [HF README](https://huggingface.co/nvidia/cbottle/blob/main/README.md)). **This decides whether we may publish the generator results or release fine-tuned weights at all.** If ambiguous, email the cBottle authors before Dec 21. |
| P5 | Where to write | **Overleaf, on the RLJ template, with Overleaf's git sync to a private `paper/` repo** (Cornell licence permitting; if not, local LaTeX in git, PDF to collaborators). | Yujin, Vinamr and Sarah comment in Overleaf without setup; git sync lets figure scripts and Claude Code edit the source. Overleaf git needs a paid or institutional plan (assumed; check Cornell's Overleaf access). |
| P6 | Repo shape | **One public repo `balloongym` (env + evaluation + wind-source adapters + generator export script); the fine-tune stays in `stratodiff`, linked.** Records and weights on Hugging Face, not in git. | Spec asks for one lightweight package; the training code needs a GPU cluster and cBottle's codebase, which reviewers won't run. |
| P7 | Repo owner | `sdean-group/balloongym` for the public release; an anonymized mirror (anonymous.4open.science) for the RLJ submission. | RLJ double-blind covers linked code (cited, [RLJ submit](https://rlj.org/submit)). |
| P8 | Licence | Apache-2.0 for code; records CC-BY-4.0 with Copernicus attribution. | Matches stratodiff, cBottle code ([GitHub](https://github.com/NVlabs/cBottle)) and BLE (assumed for BLE, verify). ERA5 is CC-BY-4.0 (cited, [ECMWF](https://confluence.ecmwf.int/spaces/DAC/pages/576396026/How+can+I+attribute+and+cite+ECMWF+data)). |
| P9 | Region | Tropics only (10S-10N) for the paper; mid-latitudes as a stated limitation. | All measured station-keeping results are tropical; BLE and FOMPC are tropical (cited, RLC report). Spec "still open" item 2. |
| P10 | Title | Option 1 below. | Names the method and the test; no "benchmark" overclaim if only station keeping is fully baselined. |

## 1. Format (verified today)

- **Venue:** RLJ, rolling; RLC 2027 needs acceptance by May 1, 2027 (cited, [RLC 2027](https://rl-conference.cc/2027/index.html)). Dec 21 is a draft, not a submission; write it in the final format so January is polish only.
- **Template:** RLJ style files, mandatory. Overleaf: <https://www.overleaf.com/read/qbrrnmgxrtpt#9b9638>; zip at rlj.org `/RLJ_Submission_Template.zip`; `[accept]` option only for camera-ready (cited, [style files](https://rlj.org/authors-guide/style-files)). Package and macro names not inspected.
- **Length:** main text 8 pages recommended, 12 strict; appendices before the references count as main text; cover page not counted (cited, [authors guide](https://rlj.org/authors-guide)). **Plan for 8.**
- **Cover page:** title, abstract, contributions box. Judged "primarily on the contributions claimed on their cover pages"; overclaiming → rejection (cited, same).
- **Supplement:** after the references, unlimited, not obliged to be read, no central claims (cited, same).
- **Disclosures:** funding and competing interests of the last 18 months; LLM use allowed, authors responsible (cited, RLC report notes, [RLJ submit](https://rlj.org/submit)).
- **No formal reproducibility checklist exists** in RLJ's guides (cited: the authors guide and style-files pages name none). The binding rules are in [supporting claims](https://rlj.org/reviewers-guide/supporting-claims): see Section 6 here.

## 2. Title options

1. *Training balloon controllers on generated winds: a diffusion wind generator that transfers to real ERA5*
2. *What a wind source must get right: balloon control from generated winds to held-out ERA5*
3. *BalloonGym: a JAX balloon benchmark scored on held-out real winds* (only if fleet station keeping and BLE physics are baselined; else overclaims)

## 3. Cover-page contributions (draft) and outline

Contributions box (each must point to a figure):
- C1. An environment that scores balloon controllers on held-out real ERA5 with a realistic forecast error, in JAX (Fig 1, Tab 1, speed number).
- C2. For station keeping, the size of the forecast error, not its shape, sets how much control a planner loses; BLE's noise is about a fifth of a day-old forecast's error (Fig 2). **measured**
- C3. A cBottle-video fine-tune that generates u, v on 18 levels (53-134 hPa) and matches held-out ERA5 on the band's wind statistics (Fig 3, Tab 2). **pending**
- C4. Controllers built on generated winds score higher on held-out ERA5 than those built on BLE's winds, raw cBottle, a random GP or a limited ERA5 archive (Fig 4). **pending; the claim the paper stands on.**

| § | Pages | Claims | Support | Status |
|---|---|---|---|---|
| 1 Introduction | 1 | Controllers are scored in the simulator they trained in; nobody can tell if they transfer to real wind. Contributions. | Fig 1 schematic | write now |
| 2 Environment and protocol | 1.5 | Tasks (station keeping; fleet station keeping), dynamics, forecast = persistence + GP readings, TWR50, held-out 2021-2022 launches, controllers (coast, greedy, MPC, MPC-truth reference, QR-DQN). Speed vs BLE. | Tab 1 (env vs BLE, RL-HAB), speed number | text now; physics-matched-to-BLE and fleet pending (Rohan) |
| 3 What a wind source must get right | 1.5 | C2: levels matter, 24 h frames cost, error size sets the loss, readings halve it, BLE noise ~5x smaller than real. | Fig 2 from `fidelity-results-2026-11-17/18`, `readings-on-results-2026-11-18`, `results/rl-fidelity-scores-2026-11-20.json` | **measured**; write now. Caveat: one July week, 32 launches |
| 4 The wind generator | 1.5 | C3: fine-tune recipe (81 channels, 20 h, 12.5k steps); band denoising error down 6x; cBottle's own channels 0.020 → 0.033 at sigma 1; quality vs held-out ERA5 incl. QBO regimes. Sampling cost. | Fig 3 (spectra, level-difference / shear stats, QBO), Tab 2 | fine-tune **measured** (spec, Dec 10; file not seen by me); quality checks, export, speed **pending** |
| 5 Transfer experiment | 1.5 | C4: each source in, held-out ERA5 out. Plus "why a generator": TWR50 vs archive size (weeks of ERA5) against generated weeks. | Fig 4 (bars + paired CI per source), Fig 5 (archive-size curve) | **pending** (Dec 14-16) |
| 6 Related work | 0.5 | See Section 5 here. | | write now |
| 7 Limitations, conclusion | 0.5 | Tropics, one season, persistence forecast not operational, kinematic vs BLE physics. | | write now, finalize after results |
| Appendix (after refs) | | Hyperparameters, per-copy tables, record contract, compute. | | as results land |

Definitions to fix before Dec 15 (experiments workstream): what "trained on a source" means for MPC (the source supplies the planner's error kernel / climatology? or only RL trains on it?), what raw cBottle supplies on the 18 levels (it has no band levels; interpolated from its pressure levels, assumed), and the limited-archive sizes. Without these, Sections 2 and 5 can't be written.

## 4. Figures and tables

| ID | Content | Owner workstream | Status |
|---|---|---|---|
| Fig 1 | Schematic: wind source → record → env → controller → held-out ERA5 score | environment | to draw (Dec 14) |
| Tab 1 | Comparison vs BLE, RL-HAB, FOMPC's JAX BLE: truth wind, forecast error, tasks, fleet, speed | environment | text now; speed pending |
| Fig 2 | Fidelity: TWR50 per degraded copy, MPC off/on, RL | experiments (existing) | **exists**: `balloongym/figures/fidelity` (plain TWR50) |
| Fig 3 | Generator vs held-out ERA5: per-level wind spectra/variance, shear between levels, QBO time series at ~50 hPa | generator quality | pending |
| Tab 2 | Wind metrics per source (ours, raw cBottle, BLE VAE, GP) vs ERA5 2021-2022 | generator quality + wind records | pending |
| Fig 4 | Transfer: TWR50 on held-out ERA5 per training source, controllers side by side, 95% paired bootstrap | experiments | pending |
| Fig 5 | TWR50 vs ERA5 archive size, generator as a line | experiments + wind records | pending |
| Tab 3 | Speed: steps/s vs BLE; generator weeks/GPU-hour | environment + generator | pending |
| Fig 6 (opt) | Example flights in ERA5 vs generated wind | wind records | nice-to-have |

## 5. Related work (key citations; all in `zermelo/research_notes/RLC submission for balloon benchmark/related_work.md`)

- Balloons: Bellemare et al. 2020 (Nature, Loon); Greaves et al. 2021 (BLE; archived Sept 2025); Pasetsky, Lin, Guo, Dean 2025/26 (FOMPC, ICRA 2026; cite in third person); Schuler et al. 2025 and RL-HAB; Haroon & Schuler 2025 (fleet coverage); Saunders et al. 2023; Agarwal et al. 2022 (Reincarnating RL on BLE); Rossi et al. 2023 (Venus balloons).
- Weather generators: cBottle (arXiv 2505.06474), cBottle-video (arXiv 2608.19008), ERA5 (Hersbach et al. 2020), BLE's VAE winds. Add GenCast/other diffusion weather models (to look up, assumed).
- Sim-to-real and fidelity: Kadian et al. 2020; Chen et al. 2022 (DR theory); Xie et al. 2021; Muratore et al. 2022; Hamed et al. 2026 (RLJ, simulator coverage).
- RLJ environment precedents: Aquatic Navigation 2024, Chargax 2025, POBAX 2025, Assistax 2026, Building2Building 2026; Raffin et al. 2024 (open-loop baseline).
- Evaluation: Patterson et al. (Empirical Design in RL), Agarwal et al. 2021 (rliable), Colas et al. 2018.

## 6. Reproducibility items (from RLJ supporting-claims and the RLC 2025 instructions, cited in the RLC report)

- Trials and what error bars encode in every caption, main text: "N launches × M seeds, 95% paired bootstrap".
- Confidence intervals, not ±sd; ≥10 RL seeds on headline cells.
- How hyperparameters were chosen, for every method including MPC; equal tuning budget.
- Train / validation / test seeds disjoint (train 100000+, val 200000+, test 0-31: measured, existing protocol); test years 2021-2022 outside generator training 2007-2019.
- Compute: training GPU-hours and per-decision time separately; generator fine-tune and sampling cost.
- Release per-run JSONL rows, configs, scripts that regenerate every figure.

## 7. What can be written now vs after results

- **Now (Dec 13-15):** cover page skeleton, Intro, Sec 2 (minus speed and physics), Sec 3 in full, Sec 4 method part, Related work, Limitations, Fig 1, Tab 1 text, appendix hyperparameters.
- **After results:** Sec 4 quality paragraph + Fig 3/Tab 2 (generator quality checks), Sec 5 entirely, abstract numbers, contributions C3-C4 wording, Tab 3.

## 8. Schedule

| Date | Paper | Repo |
|---|---|---|
| Sat Dec 13 | Decide P1-P10. Set up template, outline as section stubs, bib file. Resolve P4. | Inventory what goes public |
| Sun Dec 14 | Intro, Sec 2, Sec 3 drafts; Fig 1; fix the Sec 5 definitions with experiments | README skeleton |
| Mon Dec 15 | Related work, Sec 4 method, Limitations; Fig 3 as soon as quality checks land | Licence, attribution files, HF dataset card draft |
| Tue Dec 16 | Sec 5 with whatever transfer cells exist (placeholders marked); cover page | Quickstart runs from a clean clone on a bundled small record |
| **Wed Dec 17** | **Draft to Yujin and Vinamr (and Sarah)**: full structure, all measured sections finished, pending results visibly marked | |
| Dec 18-19 | Fill Sec 5 / Fig 4-5 as runs finish; abstract numbers | Upload records + weights (if P4 allows); figure-regeneration scripts |
| Dec 20 | Fold in feedback; tighten to 8 pages; claim-by-claim self-review as an RLJ technical reviewer | Make repo public; tag v0.1 |
| **Sun Dec 21** | Draft delivered | Repo public with README |

Rohan writes Sec 2 (dynamics, fleet station keeping) and his half of Sec 5; Shaurya writes Sec 3-4 and the rest of Sec 5 (spec: each writes their own half).

## 9. Public repo

**Contents (`balloongym`):**
- `balloongym/` package (v2): env (Gymnasium + JAX), tasks, controllers (coast, greedy, MPC, QR-DQN, PPO), belief, evaluation and `summary` (bootstrap CIs).
- `balloongym/winds/`: adapters per source (ERA5 record, generated record, BLE winds, random GP, raw cBottle).
- `scripts/`: `make_record.py` (ERA5 from ARCO), `export_generated.py` (generator HEALPix → record; needs stratodiff + cBottle), `evaluate.py`, `transfer.py`, `make_figures.py`.
- `data/sample_record.npz`: one small tropical week so tests and quickstart run offline.
- `results/`: per-run JSONL for every paper figure.
- Not in git: full records and weights → Hugging Face (dataset `balloongym-winds`: ERA5 2021-2022 test records + generated weeks; model repo for fine-tuned weights if P4 allows). Zenodo DOI at submission time (assumed useful, optional).

**README outline:** one-paragraph pitch with a flight GIF; install; 10-line quickstart; tasks table; wind sources table and how to add one; reproduce the paper (one command per figure, compute needed); record format (the contract); data and licences; citation; acknowledgements (ERA5/Copernicus, cBottle, BLE).

**Data-hosting constraints:**
- ERA5: CC-BY-4.0; redistribution and derived records allowed with credit, licence link and a note that data were modified, e.g. "Contains modified Copernicus Climate Change Service information [year]" (cited, [ECMWF attribution](https://confluence.ecmwf.int/spaces/DAC/pages/576396026/How+can+I+attribute+and+cite+ECMWF+data); exact credit line to confirm on the CDS ERA5 page).
- cBottle weights: see P4. Under Apache-2.0 (HF copy) we can release fine-tuned weights with a NOTICE. Under the NGC evaluation licence we can release neither the weights nor, strictly, the results.
- BLE winds: BLE code is Apache-2.0 and its wind dataset is released for reuse (assumed licence; verify on the BLE repo before redistributing any BLE-derived record; safer to ship a script that generates them from BLE rather than files).
- Size: 2 test years × 18 levels × tropical band at 6 h is small; global generated weeks are not. Ship tropical records only (assumed).

## 10. Risks

- P4 licence is the biggest non-scientific risk: it can block C3-C4 publication. Resolve today.
- Transfer results may not land by Dec 17; the draft then goes out with Sec 5 as a stated plan, which is fine for collaborators but not for submission.
- The fidelity results are one July week, 32 launches; per-cell differences mostly within one SE (measured, RLC report). Claim C2 only at the strength the paired intervals allow.
