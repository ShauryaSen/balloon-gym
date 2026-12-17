"""Build fast2 from fast1 (run inside ~/balloongym-transfer/fast2 after copying fast1's balloongym and scripts)."""
p = "balloongym/train.py"; s = open(p).read()
old = "    train_cases = [prepare(wind, seeds) for wind, seeds in zip(training, train_groups)]\n"
new = """    # fast2: draw a window's launches when the window is first flown (the same launches, drawn lazily), so
    # many launches per window do not cost a long serial draw before training starts.
    drawn = {}

    def train_case(i):
        if i not in drawn:
            drawn[i] = prepare(training[i], train_groups[i])
        return drawn[i]

"""
assert s.count(old) == 1; s = s.replace(old, new)
s = s.replace("anchor.earlier, train_cases[0], dynamic=True", "anchor.earlier, train_case(0), dynamic=True")
s = s.replace("            missions = train_cases[index]", "            missions = train_case(index)")
assert "train_cases" not in s
open(p, "w").write(s)
p = "scripts/fast_run.sh"; s = open(p).read()
a = "--steps 46875 --eval-every 2000 --train-missions 2184"
assert a in s
s = s.replace(a, "--steps ${FAST_STEPS:-46875} --eval-every 2000 --train-missions ${FAST_MISSIONS:-2184}")
s = s.replace("#SBATCH --time=01:00:00", "#SBATCH --time=02:30:00")
s = s.replace("# Submit through scripts/fast_loop.sh from the frozen fast1 folder.",
              "# Submit through scripts/fast_loop.sh from fast2. fast2 adds FAST_MISSIONS (training launches, default 2,184)\n"
              "# and FAST_STEPS (default 46,875), set at submission and recorded in the run manifest.")
open(p, "w").write(s)
p = "scripts/fast_loop.sh"; s = open(p).read().replace("frozen fast1 folder", "fast2 folder"); open(p, "w").write(s)
