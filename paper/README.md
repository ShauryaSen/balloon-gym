# Writing the BalloonGym report

The [condensed draft](outline.pdf) is built from [main.tex](main.tex). The [Overleaf ZIP](balloongym-overleaf.zip) contains the source, bibliography and RLJ styles. The draft omits the submission cover and extended appendices. All evidence files remain here.

For a section-by-section review, start with §3 (the suite), §5 (baselines), §6 (exploratory studies), then §4 (evaluation). Revisit related work, discussion and conclusion before polishing the introduction and abstract. See the [framing guide](FRAMING.md) and [configuration brief](CONFIGURATIONS.md) for planning notes.

[Experiments and job records](EXPERIMENTS.md) · [Baseline fleet scores](missions/fleet_baselines.md) · [Station scores](sources/v2_test.md) · [Wind-layer study](annual/README.md) · [Full fidelity evidence](fidelity/README.md) · [Earlier result inventory](WRITING-PACK.md)

## Rebuild locally

Run `make -C paper` for the PDF and zip (latexmk, TeX Live, zip). `make -C paper evidence PYTHON=python3` regenerates tables, plots and the fidelity appendix; it needs NumPy and Matplotlib, and the appendix script also reads `results/qrdqn/`.

Contains modified Copernicus Climate Change Service information (ERA5, 2019, 2021 and 2022). Neither the European Commission nor ECMWF is responsible for any use of this information.
