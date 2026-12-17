"""A narrated, bottom-up explainer of QR-DQN as we train it: Q-values, bootstrapping, quantiles, quantile regression,
the 5-step target and frozen network, replay, and our training run

    uv run scripts/make_explainer_qrdqn.py --out video/qrdqn/explainer-qrdqn.mp4 --voice kokoro:af_heart

Uses scripts/make_explainer.py's renderer. The settings named (51 quantiles, gamma 0.993, 5 steps, 2M replay, batch 32,
1 update per 4 transitions, target refresh 100, 128 balloons, 40M transitions, our 3 x 256 and 5e-5) are the code's
(balloon_sim/qrdqn.py, results/qrdqn/sweep/sweep.sh); the scores are measured (docs/qrdqn-results-2026-11-18.md). The
example rewards, distributions and dots are illustrations.
"""

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_explainer as base
from make_explainer import BLUE, GREEN, GREY, INK, MUTED, ORANGE, RED, bars, caption, clean, frame, ramp

ATOMS = 51
TAU = (np.arange(ATOMS) + 0.5) / ATOMS


def box(fig, x, y, w, h, text, colour, a=1.0, size=14):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01", transform=fig.transFigure, fc=colour, ec="none", alpha=min(0.22 * a, 0.6)))
    fig.text(x + w / 2, y + h / 2, text, fontsize=size, color=INK, ha="center", va="center", alpha=min(a, 1.0), linespacing=1.45)


def scene_question(fig, t, T):
    frame(fig, "1. The one question the agent learns to answer")
    a = ramp(t, 0.05 * T, 0.12 * T)
    box(fig, 0.08, 0.62, 0.84, 0.16, "“If I go UP now, and act well afterwards,\nhow much reward will I collect from here on?”", BLUE, a, size=20)
    names = ("up", "stay", "down")
    values = (62, 47, 55)
    for j, (name, v) in enumerate(zip(names, values)):
        b = ramp(t, (0.3 + 0.06 * j) * T, (0.34 + 0.06 * j) * T)
        box(fig, 0.15 + 0.25 * j, 0.36, 0.2, 0.16, f"Q({name}) = {v}", GREEN if j == 0 else GREY, b, size=19)
    c = ramp(t, 0.6 * T, 0.65 * T)
    fig.text(0.5, 0.28, "That number is the Q-value. Pick the action with the biggest one.", fontsize=17, color=INK, ha="center", alpha=c)
    d = ramp(t, 0.72 * T, 0.78 * T)
    fig.text(0.5, 0.2, "Reward per 3-min step: 1 inside 50 km, less outside.   Future rewards × 0.993 per step  →  it cares about ~7 hours ahead",
             fontsize=13.5, color=MUTED, ha="center", alpha=d)
    caption(fig, t, T, [(0.0, "Everything below is about learning this number well")])


def scene_bootstrap(fig, t, T):
    frame(fig, "2. Learning Q without waiting for the future: bootstrapping", "illustrative numbers")
    ax = fig.add_axes([0.06, 0.3, 0.88, 0.45])
    clean(ax)
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(-1.2, 2.2)
    ax.axis("off")
    rewards = [1, 1, 0.4, 1, 1]
    for k in range(6):
        a = ramp(t, (0.05 + 0.06 * k) * T, (0.09 + 0.06 * k) * T)
        ax.add_patch(Circle((k * 1.3, 0.6), 0.28, fc=BLUE if k == 0 else (ORANGE if k == 5 else "#dbe3ec"), ec="none", alpha=max(a, 0.05)))
        ax.text(k * 1.3, 0.6, "now" if k == 0 else f"+{k * 3} min", fontsize=11, ha="center", va="center", color="white" if k in (0, 5) else INK, alpha=a)
        if k < 5:
            ax.annotate("", (k * 1.3 + 1.0, 0.6), (k * 1.3 + 0.3, 0.6), arrowprops=dict(arrowstyle="-|>", color=MUTED, alpha=a))
            ax.text(k * 1.3 + 0.65, 1.05, f"reward {rewards[k]}", fontsize=11.5, ha="center", color=GREEN, alpha=a)
    b = ramp(t, 0.45 * T, 0.5 * T)
    ax.text(6.5, -0.3, "then: the network's own\nguess from here", fontsize=12, ha="center", va="top", color=ORANGE, alpha=b)
    c = ramp(t, 0.58 * T, 0.63 * T)
    fig.text(0.5, 0.25, "target  =  5 real rewards  +  0.993⁵ × (guess 5 steps later)", fontsize=20, color=INK, ha="center", alpha=c)
    d = ramp(t, 0.75 * T, 0.8 * T)
    fig.text(0.5, 0.17, "nudge today's guess toward the target, a little each time", fontsize=15, color=MUTED, ha="center", alpha=d)
    caption(fig, t, T, [(0.0, "Real rewards for a few steps, then trust your own guess"), (0.75, "Guesses improve each other, step by step")])


def scene_distribution(fig, t, T):
    frame(fig, "3. Why 51 numbers instead of one", "illustrative distributions")
    rng = np.random.default_rng(3)
    good = np.concatenate([rng.normal(75, 8, 700), rng.normal(30, 10, 300)])
    safe = rng.normal(61.5, 6, 1000)
    for j, (name, samples, colour, start) in enumerate((("up: often great, sometimes a disaster", good, ORANGE, 0.12), ("stay: always about the same", safe, BLUE, 0.3))):
        a = ramp(t, start * T, start * T + 1)
        ax = fig.add_axes([0.07, 0.56 - 0.3 * j, 0.55, 0.22])
        clean(ax, box=True)
        ax.hist(samples, bins=50, range=(0, 110), color=colour, alpha=0.55 * a)
        q = np.quantile(samples, TAU)
        show = ramp(t, 0.5 * T, 0.6 * T)
        ax.scatter(q, np.full(ATOMS, -3), s=16, color=INK, alpha=show * a, clip_on=False)
        ax.axvline(samples.mean(), color=GREEN, lw=2.5, alpha=ramp(t, 0.72 * T, 0.76 * T) * a)
        ax.set_xlim(0, 110)
        ax.set_yticks([])
        ax.set_title(name, fontsize=13, color=INK, alpha=a, loc="left")
        if j == 1:
            ax.set_xlabel("future reward this action leads to", color=MUTED)
    notes = [(0.5, "black dots = the 51 numbers:\nthe 1st, 3rd, 5th … 99th\npercentile of the outcomes"), (0.72, "green line = their average\n= the Q-value used to act"),
             (0.84, "same average, very\ndifferent risk: the 51\nnumbers see the difference")]
    for k, (start, text) in enumerate(notes):
        fig.text(0.67, 0.74 - 0.17 * k, text, fontsize=13.5, color=INK, alpha=ramp(t, start * T, start * T + 1), va="top", linespacing=1.45)
    caption(fig, t, T, [(0.0, "The wind is uncertain, so one action has many possible outcomes")])


def scene_quantile_regression(fig, t, T):
    frame(fig, "4. How the 51 numbers are learned: quantile regression", "a real run of the update rule on illustrative targets")
    rng = np.random.default_rng(0)
    targets = np.concatenate([rng.normal(70, 9, 6000), rng.normal(30, 9, 2500)])
    rng.shuffle(targets)
    steps = int(ramp(t, 0.2 * T, 0.85 * T) * 3000)
    theta = np.full(ATOMS, 50.0)
    for g in targets[: steps * 2 : 2]:
        theta += 0.5 * (TAU - (g < theta))
    ax = fig.add_axes([0.07, 0.3, 0.55, 0.48])
    clean(ax, box=True)
    ax.hist(targets[: max(steps * 2, 1)], bins=55, range=(0, 110), color=GREY, alpha=0.5)
    ax.scatter(np.sort(theta), np.full(ATOMS, 0), s=26, color=ORANGE, zorder=5, clip_on=False)
    ax.set_xlim(0, 110)
    ax.set_yticks([])
    ax.set_xlabel("value", color=MUTED)
    ax.set_title(f"orange: the 51 guesses after {steps:,} targets", fontsize=13, color=INK)
    rules = [(0.05, "Each guess i has a level\nτ = 1%, 3%, … 99%", INK), (0.25, "A target lands above guess i:\npush it UP by τ", GREEN),
             (0.4, "A target lands below guess i:\npush it DOWN by 1 − τ", RED), (0.6, "Balance point: τ of the targets\nfall below it = its percentile", BLUE),
             (0.85, "(the real loss is a smoothed version:\nthe quantile Huber loss)", MUTED)]
    for k, (start, text, colour) in enumerate(rules):
        fig.text(0.655, 0.78 - 0.13 * k, text, fontsize=12.5, color=colour, alpha=ramp(t, start * T, start * T + 1), va="top", linespacing=1.4)


def scene_target_network(fig, t, T):
    frame(fig, "5. Two tricks that keep learning stable")
    a = ramp(t, 0.05 * T, 0.1 * T)
    box(fig, 0.06, 0.48, 0.4, 0.3, "Frozen copy of the network\n\nmakes the targets\n(the “guess 5 steps later”)\n\nrefreshed every 100 updates", ORANGE, a, size=14)
    fig.text(0.26, 0.4, "otherwise it chases a target\nthat moves every time it learns", fontsize=12.5, color=MUTED, ha="center", alpha=ramp(t, 0.3 * T, 0.35 * T), linespacing=1.4)
    b = ramp(t, 0.45 * T, 0.5 * T)
    box(fig, 0.54, 0.48, 0.4, 0.3, "Replay memory\n\nthe last 2 million steps:\nsaw, did, reward, saw next\n\nlearn from 32 at a time", BLUE, b, size=14)
    fig.text(0.74, 0.4, "reuses experience, mixes old and new;\nsteps it got most wrong are drawn more often", fontsize=12.5, color=MUTED, ha="center",
             alpha=ramp(t, 0.7 * T, 0.75 * T), linespacing=1.4)
    caption(fig, t, T, [(0.0, "Both are standard DQN machinery, kept from BLE's recipe")])


def scene_our_run(fig, t, T):
    frame(fig, "6. How we trained it")
    rows = [(0.03, "128 balloons fly at once on one GPU", "2,048 launch points, real ERA5 wind, July 2021"),
            (0.15, "after every step: 32 updates", "keeps BLE's ratio of 1 update per 4 new transitions"),
            (0.27, "80% of flights explore", "4 h following the policy, then 2 h of random altitude walk, repeat"),
            (0.4, "312,500 steps × 128 balloons", "= 40 million transitions, about 10 million updates, 1–2 h per run"),
            (0.52, "every 2.56 million steps: validation", "64 separate launches, no exploration; keep the best weights"),
            (0.64, "at the end: the test", "32 launches never used before, flown once")]
    for k, (start, head, sub) in enumerate(rows):
        a = ramp(t, start * T, start * T + 1)
        fig.text(0.07, 0.8 - 0.105 * k, "•  " + head, fontsize=17, color=INK, alpha=a, fontweight="bold")
        fig.text(0.1, 0.8 - 0.105 * k - 0.04, sub, fontsize=13, color=MUTED, alpha=a)
    c = ramp(t, 0.78 * T, 0.82 * T)
    box(fig, 0.62, 0.3, 0.33, 0.24, "Our two changes from BLE:\n\nnetwork 3 layers × 256 (BLE: 8 × 600)\nlearning rate 5e-5 (BLE: 2e-6)\n\nchosen on validation, not test", RED, c, size=13)


def scene_result(fig, t, T):
    frame(fig, "7. Result", "measured: 5 training seeds, 32 test launches, real wind")
    a = ramp(t, 0.1 * T, 0.2 * T)
    ax = fig.add_axes([0.3, 0.32, 0.6, 0.5])
    bars(ax, ["MPC on the true wind", "RL (QR-DQN)", "MPC, 12 h", "greedy (MPC, 3 h)", "coast"], [0.438, 0.315, 0.293, 0.271, 0.081],
         [GREEN, ORANGE, BLUE, "#8ab4f8", GREY], grow=a, xmax=0.55, fmt="{:.3f}")
    ax.set_xlabel("time within 50 km", color=MUTED)
    caption(fig, t, T, [(0.0, "Same forecast and readings for RL, MPC and greedy"), (0.55, "RL 0.315 ± 0.012: beats greedy, ties 12 h MPC")])


SCENES = [
    (scene_question, "Let's build Q R D Q N from the bottom up. The agent only ever needs to answer one question. If I go up now, and act well afterwards, "
                     "how much reward will I collect from here on? Same question for stay, and for down. That number is called the Q value. "
                     "To act, you just pick the action with the biggest one. The reward is one for every three minutes inside the fifty kilometre circle, and less outside. "
                     "Rewards further in the future count a little less: each step, they are multiplied by zero point nine nine three. "
                     "So the agent effectively cares about the next seven hours or so."),
    (scene_bootstrap, "But how do you learn that number, without waiting seven hours to see what happens? You bootstrap. "
                      "Take the next five real rewards the balloon actually got. Then, instead of waiting longer, use the network's own guess of what comes after. "
                      "Five real rewards, plus the discounted guess five steps later, is the target. "
                      "The network nudges today's guess a little toward that target. Do this millions of times, and the guesses improve each other."),
    (scene_distribution, "Now the twist. The wind is uncertain, so the same action can turn out great or badly. "
                         "Going up might usually be great, but sometimes a disaster. Staying might always be about the same. "
                         "Plain D Q N learns only the average. Q R D Q N learns fifty one numbers per action: the first, third, fifth, and so on, up to the ninety ninth percentile of the outcomes. "
                         "To act, it still averages them, and that average is the Q value. But learning the whole spread makes the learning signal richer and more stable."),
    (scene_quantile_regression, "How does it learn fifty one numbers from targets? Quantile regression. Each of the fifty one guesses has a level, tau: one percent, three percent, and so on. "
                                "When a target lands above a guess, push that guess up by tau. When it lands below, push it down by one minus tau. "
                                "Watch what happens. Each guess settles where exactly tau of the targets fall below it. That is its percentile. "
                                "The real loss is a smoothed version of this rule, called the quantile Huber loss."),
    (scene_target_network, "Two more pieces keep learning stable. First, the targets are made by a frozen copy of the network, refreshed every hundred updates. "
                           "Otherwise the network would chase a target that moves every time it learns. "
                           "Second, a replay memory. It holds the last two million steps of experience, and the network learns from thirty two at a time, "
                           "drawing more often the ones it got most wrong."),
    (scene_our_run, "Here is how we trained it. One hundred and twenty eight balloons fly at once on one G P U, from two thousand and forty eight launch points, in real E R A five wind. "
                    "After every step, it does thirty two updates, which keeps B L E's ratio of one update per four new transitions. "
                    "Eighty percent of flights explore: four hours following the policy, then two hours of random altitude changes. "
                    "One run is three hundred and twelve thousand five hundred steps of one hundred and twenty eight balloons: forty million transitions, about one to two hours. "
                    "Every two and a half million steps, it flies sixty four separate validation launches, and keeps the best weights. At the end, those weights fly the thirty two test launches, once. "
                    "We changed two things from B L E, both chosen on validation: a smaller network, three layers of two hundred and fifty six units, and a higher learning rate."),
    (scene_result, "The result, over five training seeds. Q R D Q N stays within fifty kilometres zero point three one five of the time, give or take zero point zero one two. "
                   "That beats greedy, at zero point two seven one, and ties twelve hour M P C, at zero point two nine three. "
                   "All three get the same day old forecast and the same readings."),
]

base.SCENES = SCENES

if __name__ == "__main__":
    base.main()
