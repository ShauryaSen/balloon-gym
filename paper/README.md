# Writing the BalloonGym report

Open [the outline](outline.pdf) or import [the project](balloongym-overleaf.zip) into Overleaf. The main file is [main.tex](main.tex). Replace each `\prompt{...}` with your own paragraphs, fill the cover and abstract, remove unused citations and set `\outlinefalse` to hide prompts and page budgets. The [RLJ style files](https://rlj.org/authors-guide/style-files) are bundled. Nothing has been uploaded.

## The story

BalloonGym is a shared test of generalization: train on any wind source, fly the same historical launches. It sits beside Google's Balloon Learning Environment, adding interchangeable training winds and a fixed test in historical weather.

| Section | Material | Status and limits |
|---|---|---|
| Fidelity diagnosis | [Figure 1](layers/layers.png), [training layers](transfer/README.md), [planner figure](evidence/station.png), [pilot table](pilot/README.md) | Measured on 2021 weather. Exploratory. |
| Appendix | [all 73 planner and 36 learner conditions](fidelity/README.md), [planner.csv](fidelity/planner.csv), [learner.csv](fidelity/learner.csv) | July learner sweep only, except as noted there. |
| 18-level cBottle | `tools/cbottle_slot.py` and `balloongym_pair_*.py` in the separate stratodiff checkout (uncommitted) | No quality result in the paper yet. |
| 2022 training heights | [6,144 flight scores](annual/steps.csv) | 6.66, 10.02 and 10.87 hours near the station for 2, 6 and 18 heights. Includes drift as a reference. |
| 2022 training sources | [record definitions](weather/README.md) | **In progress. No scores.** BLE's local winds need a separate, compatible comparison. |
| Trust in ERA5 | [grid sensitivity](weather/README.md), [radiosonde check](sondes/README.md) | One July window. ERA5 assimilates radiosondes, so not independent. |
| Coverage and targeted observation | [July pilot](missions/july.json), [definitions](../v2/MISSIONS.md) | Provisional definitions. No trained controller. |

The planned comparison trains QR-DQN for 40 million transitions, five runs each, on limited ERA5, random field (GP), original cBottle and tuned cBottle, each with three 240-hour windows (January, April, July 2019), and on 312 ERA5 windows from 2007–2019. The same 128 launches in ERA5 2021 select each run's checkpoint. The score is on 384 launches in ERA5 2022. The forecast error scale is fixed at 3.2 m/s. Records use a 1°, 6-hour grid. The run ledger is [EXPERIMENTS.md](EXPERIMENTS.md).

## Rebuild locally

Run `make -C paper` for the PDF and zip (latexmk, TeX Live, zip). `make -C paper evidence PYTHON=python3` regenerates tables, plots and the fidelity appendix; it needs NumPy and Matplotlib, and the appendix script also reads `results/qrdqn/`.

Contains modified Copernicus Climate Change Service information (ERA5, 2019, 2021 and 2022). Neither the European Commission nor ECMWF is responsible for any use of this information.
