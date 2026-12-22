# BalloonGym figures for Section 3

Rohan, please start with the two missing figures below. Shaurya is editing the prose. The captions and labels are already in the manuscript. Each PDF automatically replaces its placeholder when the paper is compiled.

## Figure 1 · Benchmark overview

Save as `overview.pdf`. See the opening of Section 3 and Section 3.2.

Show one decision and its consequences. The agent sends an altitude command to the simulator. The vehicle model and underlying winds determine the next balloon position. The observation model combines the forecast, measurements along the path, vehicle information and mission progress to produce the next observation.

- Keep the underlying wind field on the simulator side. The agent sees forecasts and measurements.
- Show the training reward at each step and the mission score computed from the completed trajectory as separate outputs.
- Make one controlled comparison visible. For example, two forecasts can be evaluated with the same launch and underlying winds. The resulting trajectories may differ.

## Figure 2 · Steering by changing altitude

Save as `climb.pdf`. See Section 3.1.

Draw a side view with altitude on the vertical axis and horizontal position on the other. Place a station to the left of the balloon. Show lower winds blowing right and higher winds blowing left. Trace one continuous path that initially drifts away from the station during ascent, then turns back as the balloon enters the higher layer. Mark the start and direction of travel.

Use a schematic trajectory. If you include a time scale, a 3 km climb at the reference maximum rate takes just over eight hours. The operating band is 14.3–20.2 km. Keep the trajectory within that band.

## Handoff

- Export tightly cropped vector PDFs, with no caption or figure number inside the artwork. Match the navy, teal and orange of [the mission illustration](../missions.tex). Check that labels are legible at paper width.
- Include the editable artwork alongside each PDF. Leave the manuscript, the compiled paper and Figures 3–5 out of the figure commit.
- From the repository root, preview the result in a temporary directory with the commands below. The build uses the existing LaTeX and BibTeX files.

~~~sh
cd paper
out=$(mktemp -d)
latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir="$out" main.tex
echo "$out/main.pdf"
~~~
