"""A narrated code walkthrough of the two fidelity figures, drawn as an editor with the real files and line numbers

    uv run --with pygments scripts/make_walkthrough.py --out video/walkthrough/walkthrough.mp4 --voice kokoro:af_heart

Each segment is one narration and one still view: a figure, or a file scrolled to a line with some lines
highlighted, sometimes with a terminal panel. The editor is drawn here (dark theme, pygments colours); it is not a
screen recording. The code, line numbers, commands and terminal output are the repository's.
"""

import argparse
import subprocess
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import BashLexer, PythonLexer
from pygments.token import Token

ROOT = Path(__file__).resolve().parents[1]
W, H = 1920, 1080
MONO, UI = "/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNS.ttf"
SIZE, LINE = 17, 26
BG, SIDE, BAR, TAB, STATUS = "#1e1e1e", "#252526", "#333333", "#2d2d2d", "#007acc"
TEXT, DIM, BAND, EDGE = "#d4d4d4", "#858585", "#3a3d41", "#E69F00"
COLOURS = {Token.Keyword: "#c586c0", Token.Keyword.Constant: "#569cd6", Token.Name.Function: "#dcdcaa", Token.Name.Class: "#4ec9b0",
           Token.Name.Builtin: "#4ec9b0", Token.Name.Decorator: "#dcdcaa", Token.Literal.String: "#ce9178", Token.Literal.Number: "#b5cea8",
           Token.Comment: "#6a9955", Token.Operator.Word: "#569cd6", Token.Name.Namespace: "#4ec9b0", Token.Name.Variable: "#9cdcfe"}
X_ACT, X_SIDE, X_CODE = 52, 300, 300
TREE = ["balloon-sim", "  balloon_sim/", "    belief.py", "    degrade.py", "    fidelity.py", "    qrdqn.py", "    station_env.py", "  scripts/",
        "    fit_measured_kernel.py", "    measure_error_covariance.py", "    plot_readings_on.py", "    plot_rl_vs_mpc.py", "    run_fidelity.py",
        "    score_fidelity_on.py", "    submit_fidelity.py", "    train_qrdqn.py", "  results/", "    qrdqn/sweep/sweep.sh",
        "    readings-on-scores-2026-11-18.json", "    rl-fidelity-scores-2026-11-20.json", "  figures/", "    fidelity/readings-on.png",
        "    fidelity/rl-vs-mpc.png", "    error-covariance/reach.png"]


def font(path: str, size: int, index: int = 0) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size, index=index)


def colour(token) -> str:
    while token is not Token:
        if token in COLOURS:
            return COLOURS[token]
        token = token.parent
    return TEXT


def tokens_by_line(text: str, bash: bool) -> list[list[tuple[str, str]]]:
    lines, current = [], []
    for token, value in lex(text, BashLexer() if bash else PythonLexer()):
        parts = value.split("\n")
        for i, part in enumerate(parts):
            if i:
                lines.append(current)
                current = []
            if part:
                current.append((part, colour(token)))
    lines.append(current)
    return lines


def chrome(draw: ImageDraw.ImageDraw, path: str, status: str) -> None:
    ui, small = font(UI, 16), font(UI, 14)
    draw.rectangle((0, 0, X_ACT, H), fill=BAR)
    for k in range(5):
        draw.rounded_rectangle((14, 20 + 52 * k, 38, 44 + 52 * k), 5, outline="#858585" if k else "#ffffff", width=2)
    draw.rectangle((X_ACT, 0, X_SIDE, H), fill=SIDE)
    draw.text((X_ACT + 18, 12), "EXPLORER", font=small, fill="#bbbbbb")
    for k, entry in enumerate(TREE):
        name = entry.strip()
        y = 44 + 25 * k
        here = path.endswith("/" + name) and not name.endswith("/")
        if here:
            draw.rectangle((X_ACT, y - 3, X_SIDE, y + 21), fill="#37373d")
        text = name if len(name) < 27 else name[:25] + "…"
        draw.text((X_ACT + 14 + 9 * (len(entry) - len(entry.lstrip())), y), text, font=small, fill="#ffffff" if here else "#cccccc" if name.endswith("/") or k == 0 else "#a9a9a9")
    draw.rectangle((X_SIDE, 0, W, 38), fill=SIDE)
    name = Path(path).name
    width = int(draw.textlength(name, font=ui)) + 44
    draw.rectangle((X_SIDE, 0, X_SIDE + width, 38), fill=BG)
    draw.rectangle((X_SIDE, 0, X_SIDE + width, 2), fill=STATUS)
    draw.text((X_SIDE + 22, 9), name, font=ui, fill="#ffffff")
    draw.text((X_SIDE + 18, 44), path.replace("/", "  ›  "), font=small, fill=DIM)
    draw.rectangle((0, H - 26, W, H), fill=STATUS)
    draw.text((14, H - 23), "  main      balloon-sim", font=small, fill="#ffffff")
    draw.text((W - 14 - draw.textlength(status, font=small), H - 23), status, font=small, fill="#ffffff")


def note_box(draw: ImageDraw.ImageDraw, note: str, bottom: int) -> None:
    if not note:
        return
    f = font(UI, 23)
    lines = note.split("\n")
    width = int(max(draw.textlength(line, font=f) for line in lines)) + 56
    height = 34 * len(lines) + 30
    x0, y0 = W - width - 34, bottom - height - 22
    draw.rounded_rectangle((x0, y0, x0 + width, y0 + height), 12, fill="#fff8e6", outline=EDGE, width=3)
    for k, line in enumerate(lines):
        draw.text((x0 + 28, y0 + 15 + 34 * k), line, font=f, fill="#1b1f24")


def code_view(seg: dict) -> Image.Image:
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    path = seg["file"]
    lines = tokens_by_line((ROOT / path).read_text(), bash=path.endswith(".sh"))
    terminal = seg.get("term")
    panel = (34 + 26 * len(terminal) + 22) if terminal else 0
    bottom = H - 26 - panel
    chrome(draw, path, f"Ln {seg['hl'][0][0]}, Col 1     Spaces: 4     UTF-8     {'Shell Script' if path.endswith('.sh') else 'Python'}")
    mono = font(MONO, SIZE)
    advance = draw.textlength("M", font=mono)
    top, y0 = seg["top"], 76
    shown = (bottom - y0) // LINE
    highlighted = {n for a, b in seg["hl"] for n in range(a, b + 1)}
    for row in range(shown):
        n = top + row
        if n > len(lines):
            break
        y = y0 + row * LINE
        if n in highlighted:
            draw.rectangle((X_CODE, y - 2, W, y + LINE - 2), fill=BAND)
            draw.rectangle((X_CODE, y - 2, X_CODE + 5, y + LINE - 2), fill=EDGE)
        draw.text((X_CODE + 64 - draw.textlength(str(n), font=mono), y), str(n), font=mono, fill="#ffffff" if n in highlighted else "#6e7681")
        x = X_CODE + 86
        for text, shade in lines[n - 1]:
            if x > W:
                break
            draw.text((x, y), text, font=mono, fill=shade if (n in highlighted or not highlighted) else _dim(shade))
            x += advance * len(text)
        if n in seg.get("ul", ()):  # the line being spoken about: a brighter band and an underline under its text
            raw = "".join(text for text, _ in lines[n - 1])
            start = X_CODE + 86 + advance * (len(raw) - len(raw.lstrip()))
            draw.rectangle((start, y + LINE - 5, min(x, W - 20), y + LINE - 2), fill="#ffd866")
            draw.polygon([(X_CODE + 70, y + 4), (X_CODE + 82, y + 11), (X_CODE + 70, y + 18)], fill="#ffd866")
    if terminal:
        y = bottom
        draw.rectangle((X_SIDE, y, W, H - 26), fill="#181818")
        draw.line((X_SIDE, y, W, y), fill="#3c3c3c", width=2)
        draw.text((X_SIDE + 22, y + 8), "TERMINAL", font=font(UI, 14), fill="#ffffff")
        for k, line in enumerate(terminal):
            draw.text((X_SIDE + 22, y + 38 + 26 * k), line, font=mono, fill="#7ee787" if line.startswith("$") else TEXT)
    note_box(draw, seg.get("note", ""), bottom)
    return image


def _dim(shade: str) -> str:
    r, g, b = (int(shade[i : i + 2], 16) for i in (1, 3, 5))
    mix = lambda c, base: int(0.62 * c + 0.38 * base)
    return f"#{mix(r, 30):02x}{mix(g, 30):02x}{mix(b, 30):02x}"


def image_view(seg: dict) -> Image.Image:
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    chrome(draw, seg["file"], "Image preview")
    picture = Image.open(ROOT / seg["file"]).convert("RGB")
    room = (W - X_CODE - 80, H - 76 - 26 - 60 - (150 if seg.get("note") else 0))
    scale = min(room[0] / picture.width, room[1] / picture.height)
    picture = picture.resize((int(picture.width * scale), int(picture.height * scale)), Image.LANCZOS)
    x0 = X_CODE + 40 + (room[0] - picture.width) // 2
    y0 = 76 + 30 + (room[1] - picture.height) // 2
    image.paste(picture, (x0, y0))
    if seg.get("box"):
        a, b, c, d = seg["box"]
        draw.rectangle((x0 + a * picture.width, y0 + b * picture.height, x0 + c * picture.width, y0 + d * picture.height), outline=EDGE, width=6)
    note_box(draw, seg.get("note", ""), H - 26)
    return image


def code(file, top, hl, say, note="", term=None):
    return {"kind": "code", "file": file, "top": top, "hl": hl, "say": say, "note": note, "term": term}


def steps(file, top, band, note, *spoken):
    """One view, spoken a sentence at a time: each (sentence, lines) underlines its lines while it is said"""
    return [{"kind": "code", "file": file, "top": top, "hl": [band], "say": say, "note": note, "term": None, "ul": tuple(lines), "pad": 0.3}
            for say, lines in spoken]


def img(file, say, box=None, note=""):
    return {"kind": "image", "file": file, "say": say, "box": box, "note": note}


FIG1, FIG2 = "figures/fidelity/readings-on.png", "figures/fidelity/rl-vs-mpc.png"
RECORD = "records/era5_tropics_jul2021_l18_1h.npz"

SEGMENTS = [
    img(FIG1, "These are the two figures I want to walk through. For each one, I'll say what it shows, and then trace it back through the code: "
              "where the experiment is defined, where it ran, and where the numbers live.", note="Figure 1: MPC, readings off vs on"),
    img(FIG1, "Figure one is M P C only. Each panel makes the wind model wrong in one way. Fewer altitude levels. Fewer frames in time. A coarser grid. "
              "The y axis is control lost: zero means nothing lost, and one means no better than drifting. "
              "Grey is M P C planning on the wrong wind alone. Blue is the same, with the balloon's own wind readings switched on. Readings roughly halve the loss.",
        box=(0.03, 0.1, 0.752, 0.9), note="grey = readings off     blue = readings on\ncontrol lost: 0 = nothing, 1 = drifting"),
    img(FIG1, "The fourth panel is forecast error instead. Four error models, each scaled to the same size. Dashed is readings off, solid is readings on. "
              "With readings off, the four models look alike. With readings on, they separate: smooth, long range errors are corrected best.",
        box=(0.755, 0.1, 0.995, 0.9), note="dashed = off     solid = on\nsmooth errors are corrected best"),
    img(FIG2, "Figure two adds R L, in orange. For R L, the wrong wind model is the simulator it trains in. It is then tested in the real wind. "
              "R L loses much less than M P C to forecast error, but more when its simulator has too few altitude levels. "
              "R L has three to five training seeds per copy so far.", note="orange = RL trained inside the wrong copy,\ntested in the real wind"),

    code("balloon_sim/fidelity.py", 24, [(38, 40), (45, 46)],
         "Everything starts in fidelity dot p y. These five lines are the experiment's design. The level counts. The frame spacings. The grid spacings. "
         "The four error models. And the five error sizes, in metres per second.", note="the x-axes of both figures\nare defined here"),
    code("balloon_sim/fidelity.py", 24, [(26, 36)],
         "Just above are the task constants. A three minute step. A twelve hour planning horizon. A replan every seventy two minutes. "
         "Nine hundred and sixty steps, which is two days. A fifty kilometre station radius. And launches within ten degrees of the equator.",
         note="task: 3 min steps, 12 h horizon,\n960 steps, 50 km, 10°S–10°N"),
    code("balloon_sim/fidelity.py", 112, [(118, 118), (136, 139)],
         "On copies, line one eighteen, joins those into thirty four copies. Readings on cells, line one thirty six, makes one flight per copy, per launch. "
         "Thirty four copies times thirty two launches is one thousand and eighty eight flights.", note="34 copies × 32 launches = 1,088 flights"),
    code("balloon_sim/degrade.py", 58, [(68, 74)],
         "What does a wrong copy look like? That's degrade dot p y. Levels keeps n of the eighteen altitude levels, evenly spaced, and interpolates between them. "
         "With one level, it's just the average wind, so there is nothing to steer with. Frames and grid, right below, do the same thing in time and in space.",
         note="levels(truth, n): keep n of 18 levels\nframes and grid: same idea"),
    code("balloon_sim/degrade.py", 236, [(239, 255)],
         "Error model builds the forecast errors. Pick a model. Generate its error field. Then, on the last line, scale it to the requested size and subtract it from the truth.",
         note="forecast = truth − error,\nscaled to the size on the x-axis"),

    code("scripts/run_fidelity.py", 45, [(69, 71)],
         "One flight is the function fly one, in run fidelity dot p y. With readings off, line seventy: build the copy, and M P C plans on it as a plain field. That gives the grey line.",
         note="grey line: Truth(copied)\nMPC trusts the copy completely"),
    code("scripts/run_fidelity.py", 45, [(56, 61)],
         "With readings on, line fifty six. Build the same copy. Load that copy's own measured kernel. And wrap both in a kernel belief, which corrects the copy using readings. That gives the blue line.",
         note="blue line: KernelBelief(copied, …)\nthe copy, corrected by readings"),
    code("scripts/run_fidelity.py", 45, [(75, 78)],
         "Then M P C is built on that belief, and line seventy eight flies it in the truth. It is always flown in the truth. Only what the controller believes changes.",
         note="fleet.fly(…, truth, …)\nalways flown in the true wind"),
    code("scripts/run_fidelity.py", 45, [(82, 86)],
         "Each flight writes one row, with the time within fifty kilometres and the full configuration. Those rows are the raw data behind figure one.",
         note="one row per flight →\nresults/rows-readings-on-2026-11-18.jsonl"),
    code("scripts/submit_fidelity.py", 17, [(19, 32)],
         "The sweep was launched from submit fidelity dot p y, on the cluster, as a Slurm array with four flights per task.",
         term=[f"$ uv run scripts/submit_fidelity.py --record {RECORD} --arm readings_on --name readings-on-2026-11-18", "1088 cells in 272 tasks of 4"],
         note="run on Unicorn, CPU only\nabout 18 s per flight"),

    code("balloon_sim/belief.py", 288, [(290, 301)],
         "So how do the readings work? For M P C, it's this class, kernel belief. The first lines of the docstring give the formula: the forecast, plus a kernel weighted correction from the readings.",
         note="corrected = F(x) + k(x, X) K⁻¹ (y − F(X))"),
    code("balloon_sim/belief.py", 288, [(308, 311)],
         "The settings are right here. Thin equals six: one reading every sixth step, so every eighteen minutes. Each reading is assumed to be off by half a metre per second. "
         "And the correction is applied to the next fourteen hours of the forecast.", note="1 reading per 18 min\nnoise 0.5 m/s, window 14 h"),
    code("balloon_sim/belief.py", 304, [(322, 328)],
         "And this is the kernel between two readings. Three parts multiplied together: sideways, altitude, and time, times the error size squared.",
         note="K = sigma² × side × alt × time"),

    code("scripts/measure_error_covariance.py", 50, [(52, 59)],
         "Where do those three parts come from? We measured them. Error field computes the truth minus the forecast, where the forecast is the truth twenty four hours earlier. "
         "Line fifty nine removes each level's mean.", note="error = truth − truth 24 h earlier\n8 weeks of ERA5, not the test week"),
    code("scripts/measure_error_covariance.py", 62, [(75, 83)],
         "Measure then shifts that error field against itself. East, on line seventy six. North, on seventy nine. And in time, on eighty three. Each shift gives one correlation.",
         note="shift, then correlate:\neast, north, time"),
    code("scripts/measure_error_covariance.py", 62, [(85, 94)],
         "And in altitude, it correlates every pair of levels, which gives an eighteen by eighteen table.", note="altitude: an 18 × 18 table"),
    code("scripts/fit_measured_kernel.py", 56, [(61, 76)],
         "Fit measured kernel turns those measurements into a valid kernel. Sideways, it tries three Matern shapes and keeps the best: "
         "one thousand and fifty five kilometres east, and seven hundred and fifteen north. Time is fitted on the first twelve hours only, and gives ten point eight hours.",
         note="sideways: Matern 3/2, 1,055 km E, 715 km N\ntime: 10.8 h"),
    code("scripts/fit_measured_kernel.py", 56, [(78, 87)],
         "Altitude keeps the measured table itself, averaged over the eight weeks.", note="altitude: the measured table,\nmean of 8 weeks"),
    img("figures/error-covariance/reach.png",
        "This is that measurement as a picture. The middle panel is the important one. Two to three kilometres above or below a reading, the error flips sign. "
        "The kernel we assumed before could not express that.", box=(0.4, 0.14, 0.64, 0.92), note="results/measured-kernel-2026-11-18.json"),

    code("balloon_sim/fidelity.py", 152, [(165, 168)],
         "Now the score. Line one sixty five is the whole formula: truth minus copy, over truth minus coast, as a ratio of means. "
         "The next three lines are the bootstrap: resample the thirty two launches ten thousand times, and take the middle ninety five percent.",
         note="control lost =\n(truth − copy) / (truth − coast)"),
    code("scripts/score_fidelity_on.py", 40, [(47, 60)],
         "Score fidelity on dot p y reads the row files, applies that score to every copy, and writes one results file. "
         "If you ask me for a number, this is where I get it. I run this script, and it prints control lost for every copy: M P C off, M P C on, and R L.",
         term=["$ uv run scripts/score_fidelity_on.py", "copy                     MPC off  MPC on   RL (seeds)", "levels:10                  0.08    0.08    0.04 (5)",
               "levels:9                   0.10    0.06    0.02 (5)", "levels:6                   0.33    0.13    0.09 (4)",
               "levels:3                   0.75    0.34    0.48 (4)", "levels:2                   0.92    0.49    0.63 (5)",
               "levels:1                   0.95    0.48    0.96 (5)"], note="every number in both figures\ncomes from this script"),
    code("scripts/plot_readings_on.py", 14, [(20, 24), (36, 39)],
         "And plot readings on dot p y draws figure one from that results file. That's the full chain for figure one.",
         note="figure 1 = plot_readings_on.py\n← readings-on-scores-2026-11-18.json"),

    img(FIG2, "Now the orange line: R L. I'll go through the observation, the readings, training, and then how the sweep ran.", box=(0.03, 0.2, 0.34, 0.97),
        note="Figure 2: RL trained inside each copy"),
    code("balloon_sim/station_env.py", 1, [(7, 15)],
         "The environment is station env dot p y, and the docstring lists the observation. First, seven numbers about the balloon: its altitude, "
         "the heading to the station as a sine and cosine, the distance to the station, and its last command. "
         "Then, for each altitude slot, three numbers about the wind there: its uncertainty, its angle to the station, and its speed.",
         note="observation = 7 about the balloon\n+ 3 per altitude slot"),
    code("balloon_sim/station_env.py", 101, [(112, 113)],
         "In code, that's the function observe. Lines one twelve and one thirteen build the seven balloon numbers.", note="observe(): the 7 ambient numbers"),
    code("balloon_sim/station_env.py", 101, [(115, 120)],
         "Line one fifteen gets the corrected wind column. The next lines turn each level into its three numbers: uncertainty, angle, and speed.",
         note="per level: [sd, angle, speed]"),
    code("balloon_sim/station_env.py", 101, [(122, 125)],
         "Then the column is re-centred on the balloon's own level, and padded outside the flight band. "
         "Seven, plus thirty five slots times three, is one hundred and twelve numbers. That is everything the network sees.",
         note="7 + 35 × 3 = 112 numbers\nno map, no clock"),
    code("balloon_sim/station_env.py", 75, [(82, 82), (88, 89), (97, 100)],
         "The corrected column comes from this function. It's the same maths as M P C's belief. Prior, on line eighty two, is the forecast at each level. "
         "Capital K, on eighty eight, is the kernel between the stored readings. Line ninety seven is the forecast plus the correction. And line one hundred is the uncertainty.",
         note="same correction as MPC's,\nonly at the balloon's column"),
    code("balloon_sim/station_env.py", 126, [(136, 143)],
         "Here is one step. Apply the action. Move in the true wind. Line one thirty eight is the reading: the true wind minus the forecast. "
         "Every sixth step, it's stored, keeping the last forty eight.", note="reading = truth − forecast\nevery 6th step, last 48 kept"),
    code("balloon_sim/station_env.py", 126, [(128, 130)],
         "And the reward is two lines. One inside fifty kilometres. Outside, zero point four, halving every hundred kilometres.",
         note="reward: 1 inside 50 km,\nelse 0.4 × 2^(−(d−50)/100)"),

    *steps("balloon_sim/qrdqn.py", 35, (37, 56), "BLE's recipe; our 2 changes:\nlayers 3 × 256, learning rate 5e-5",
           ("The agent is Q R D Q N dot p y. This config is the Balloon Learning Environment's recipe.", [37]),
           ("Fifty one quantiles per action.", [40]),
           ("A discount of zero point nine nine three.", [41]),
           ("Five step returns.", [42]),
           ("A batch of thirty two.", [45]),
           ("A two million step replay memory.", [46]),
           ("One update for every four transitions, and a target network refreshed every hundred updates.", [47, 48]),
           ("We changed two things, chosen on validation. First, the network: three layers, with two hundred and fifty six hidden units.", [38, 39]),
           ("Second, the learning rate: five e minus five. The values on screen are the defaults, which are B L E's. Our runs override them from the command line.", [43]),
           ("These are the exploration settings: eighty percent of episodes, eighty steps of policy, then forty steps of random walk.", [51, 52, 53]),
           ("And one hundred and twenty eight balloons fly in parallel.", [56])),
    *steps("balloon_sim/qrdqn.py", 60, (62, 82), "112 → 256 → 256 → 3 × 51\nact = argmax of the mean",
           ("The network is plain. This line sets the layer sizes: the observation, then the hidden layers, then three actions times fifty one quantiles.", [64]),
           ("Quantiles runs each layer, with a ReLU in between.", [75, 76]),
           ("And reshapes the output to three actions by fifty one quantiles.", [78]),
           ("Act takes the mean over the fifty one quantiles, then the arg max over the three actions. That is the whole policy.", [82])),
    *steps("balloon_sim/qrdqn.py", 216, (220, 228), "target = 5-step reward\n+ discount × target network",
           ("This is the loss. Theta is the network's fifty one quantiles, for the action that was actually taken.", [222]),
           ("Next q is the frozen target network's quantiles, five steps later.", [223]),
           ("Best is the target network's best action there, and bootstrap is its quantiles for that action.", [224, 225]),
           ("The goal is the five step reward, plus the discount times those quantiles.", [226]),
           ("And the quantile Huber loss pulls theta toward the goal.", [227, 228])),
    *steps("balloon_sim/qrdqn.py", 245, (247, 273), "128 balloons per step\n→ 32 gradient updates",
           ("Vector step is one training step. The policy picks an action for each of the one hundred and twenty eight balloons.", [250]),
           ("The explorer may replace it with a random walk action.", [251]),
           ("All the balloons step in the simulator.", [252]),
           ("Their transitions go into the replay memory.", [253]),
           ("Episodes that finished restart from a new training launch.", [254, 255, 256]),
           ("Then, once the warm up is over, it runs thirty two gradient updates.", [259, 269])),
    *steps("balloon_sim/qrdqn.py", 124, (126, 143), "80% of episodes:\n4 h policy, 2 h random walk",
           ("This is exploration. At the start of an episode, it decides whether that episode explores at all. Eighty percent do.", [128]),
           ("Each step, a phase clock advances, and the phase switches when it is due: eighty steps of policy, then forty of the walk.", [134, 135, 136, 137]),
           ("During the walk, a target pressure drifts by random steps.", [140]),
           ("The balloon goes up or down toward that target.", [142]),
           ("And the last line returns the walk's action when exploring, and the policy's action otherwise.", [143])),

    *steps("scripts/train_qrdqn.py", 63, (65, 70), "train 2,048 / validate 64 / test 32\nseeds never overlap",
           ("Train Q R D Q N dot p y ties it together. This line loads the true wind and its day old forecast.", [65]),
           ("This one builds the environment, with the measured kernel and the forecast's error size.", [67]),
           ("Then three sets of launches. Two thousand and forty eight for training.", [68]),
           ("Sixty four for validation.", [69]),
           ("And the thirty two test launches, the same ones M P C flew.", [70])),
    *steps("scripts/train_qrdqn.py", 63, (72, 78), "--copy: train inside the wrong wind\nsame forecast error in every copy",
           ("These lines are the fidelity experiment for R L. If the copy flag is set,", [73]),
           ("the training wind becomes the copy.", [75]),
           ("And its forecast is the copy, minus the real forecast error. So the forecast error is the same in every copy, and only the wind differs.", [76]),
           ("Training then runs inside that simulated wind and forecast.", [78])),
    *steps("scripts/train_qrdqn.py", 63, (84, 97), "checkpoint chosen inside the copy,\nas someone with only the simulator would",
           ("The training loop runs in chunks.", [84, 85]),
           ("Every twenty thousand steps, it flies the validation launches, inside the copy.", [88, 89]),
           ("With a copy, it also logs validation in the real wind. But that number chooses nothing.", [91, 92]),
           ("And it keeps the weights with the best validation score.", [93, 94])),
    *steps("scripts/train_qrdqn.py", 72, (99, 105), "test: real wind, real forecast\n→ test.json",
           ("At the end, the best weights fly the thirty two test launches. Notice the arguments: truth and forecast. The real ones, not the copy.", [102]),
           ("The score for each launch is written to test dot jay son. That is what goes into figure two.", [103, 104])),
    *steps("results/qrdqn/sweep/sweep.sh", 1, (8, 21), "35 winds × 5 seeds = 175 runs\n312,500 × 128 = 40 million steps each",
           ("The R L sweep ran from this script, on the cluster's G P Us, as a Slurm array.", [8]),
           ("Each task reads its seed and its copy from a list of one hundred and seventy five runs.", [14, 16]),
           ("And launches training: three hundred and twelve thousand five hundred steps of one hundred and twenty eight balloons, which is forty million transitions.", [19, 20]),
           ("With our overrides: the learning rate, three layers, and two hundred and fifty six units.", [21])),
    *steps("scripts/score_fidelity_on.py", 54, (62, 73), "RL's reference = RL trained on the truth\n(results/qrdqn/r2-C1..5)",
           ("The same scoring script handles R L. Coast is the floor, as before.", [62]),
           ("The reference is R L trained on the true wind, averaged over its five seeds.", [63]),
           ("Each copy's runs are collected from their test files.", [65, 66, 67]),
           ("And the score compares the copy's average policy with that reference.", [72])),
    *steps("scripts/plot_rl_vs_mpc.py", 16, (23, 26), "figure 2 = plot_rl_vs_mpc.py",
           ("And plot R L versus M P C draws figure two, from the two results files.", [23, 24])),
    img(FIG2, "So, to summarise where everything lives. Figure one comes from run fidelity, with the readings on arm. Figure two adds train Q R D Q N, with the copy flag. "
              "The observation is in station env, in observe. The readings are in kernel belief for M P C, and in column for R L. The kernel comes from measure error covariance. "
              "And every number comes out of score fidelity on.",
        note="observation → station_env.py: observe()\nreadings → belief.py: KernelBelief, station_env.py: _column()\nnumbers → scripts/score_fidelity_on.py"),
]


def render(job: tuple[int, str, str]) -> str:
    index, work, voice = job
    seg = SEGMENTS[index]
    still, audio, out = f"{work}/{index:02d}.png", f"{work}/{index:02d}.wav", f"{work}/{index:02d}.mp4"
    (code_view(seg) if seg["kind"] == "code" else image_view(seg)).save(still)
    if voice.startswith("kokoro:"):
        subprocess.run(["uv", "run", "--no-project", "--python", "3.12", "--with", "kokoro-onnx", "--with", "soundfile", "python",
                        str(ROOT / "scripts/kokoro_say.py"), voice.removeprefix("kokoro:"), audio, seg["say"]], check=True, capture_output=True)
    else:
        audio = f"{work}/{index:02d}.aiff"
        subprocess.run(["say", "-v", voice, "-o", audio, seg["say"]], check=True)
    seconds = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", audio], capture_output=True, text=True, check=True).stdout)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "10", "-i", still, "-i", audio, "-af", f"adelay={100 if 'pad' in seg else 250}:all=1,apad",
                    "-t", f"{seconds + seg.get('pad', 0.75):.2f}", "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p", "-r", "10", "-c:a", "aac", "-b:a", "128k",
                    "-ar", "44100", "-ac", "1", out], check=True)
    return out


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--out", default="video/walkthrough/walkthrough.mp4")
    ask.add_argument("--voice", default="kokoro:af_heart")
    ask.add_argument("--stills", action="store_true", help="only draw the stills, to check them")
    a = ask.parse_args()
    out = Path(a.out)
    work = out.parent / "parts"
    work.mkdir(parents=True, exist_ok=True)
    if a.stills:
        for i, seg in enumerate(SEGMENTS):
            (code_view(seg) if seg["kind"] == "code" else image_view(seg)).save(work / f"{i:02d}.png")
        return
    with Pool(6) as pool:
        parts = pool.map(render, [(i, str(work), a.voice) for i in range(len(SEGMENTS))])
    (work / "list.txt").write_text("".join(f"file '{Path(p).resolve()}'\n" for p in parts))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(work / "list.txt"), "-c", "copy", str(out)], check=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
