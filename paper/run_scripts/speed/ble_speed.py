"""BLE (as installed, source unmodified) station-keeping speed on one core, default generative wind and default env.
Mirrors eval_lib.eval_agent's loop (env.seed, env.reset, agent.begin_episode, env.step / agent.step), timing env and agent apart.

    python ble_speed.py OUT.json [episodes]
"""
import cProfile, io, json, platform, pstats, sys, time
import numpy as np
# eval.py's import order: with the pinned tensorflow-probability 0.16, importing tensorflow before tfp fails the TF>=2.8 check
from balloon_learning_environment.env import balloon_env  # noqa: F401
from balloon_learning_environment.eval import eval_lib
from balloon_learning_environment.utils import run_helpers
from balloon_learning_environment.agents import agent as base_agent
import gym

out = sys.argv[1]
n_eps = int(sys.argv[2]) if len(sys.argv) > 2 else 5
T = time.perf_counter
t = T()
env = gym.make('BalloonLearningEnvironment-v0', wind_field_factory=run_helpers.get_wind_field_factory('generative'))
make_s = T() - t
res = {"host": platform.node(), "make_s": make_s, "python": sys.version.split()[0]}
import jax, tensorflow
res["versions"] = {"jax": jax.__version__, "tensorflow": tensorflow.__version__, "numpy": np.__version__, "gym": gym.__version__,
                   "jax_backend": jax.default_backend()}

# reset: the first (compiles/loads the VAE) and the median of 20 after it
env.seed(0); t = T(); obs = env.reset(); res["first_reset_s"] = T() - t
resets = []
for i in range(20):
    env.seed(1000 + i); t = T(); env.reset(); resets.append(T() - t)
res["resets_s"] = resets; res["reset_median_s"] = float(np.median(resets))


def episode(agent, seed, max_steps=960):
    env.seed(seed); obs = env.reset()
    action = agent.begin_episode(obs)
    env_s = agent_s = 0.0; n = 0; inside = 0
    while n < max_steps:
        t = T(); obs, reward, done, info = env.step(action); t1 = T()
        action = agent.step(reward, obs); t2 = T()
        env_s += t1 - t; agent_s += t2 - t1; n += 1
        inside += eval_lib._balloon_is_within_radius(env.get_simulator_state().balloon_state, env.radius)  # as eval_lib counts it
        if done:
            break
    agent.end_episode(reward, done)
    return {"seed": seed, "steps": n, "env_s": env_s, "agent_s": agent_s, "twr50": inside / n, "done": bool(done)}


run_helpers.bind_gin_variables("station_seeker", None, [])  # once: none of the three agents has a gin file; gin locks after
res["agents"] = {}
for name in ["random", "station_seeker", "perciatelli44"]:
    t = T()
    agent = run_helpers.create_agent(name, env.action_space.n, observation_shape=env.observation_space.shape)
    create_s = T() - t
    agent.set_mode(base_agent.AgentMode.EVAL)
    eps = [episode(agent, 5000 + i) for i in range(n_eps)]
    total = [e["steps"] / (e["env_s"] + e["agent_s"]) for e in eps]
    envonly = [e["steps"] / e["env_s"] for e in eps]
    res["agents"][name] = {"create_s": create_s, "episodes": eps, "steps_per_s_median": float(np.median(total)),
                           "env_steps_per_s_median": float(np.median(envonly))}
    json.dump(res, open(out, "w"), indent=1)
    print(name, json.dumps(res["agents"][name] | {"episodes": [(e["steps"], round(e["env_s"], 1), round(e["agent_s"], 1)) for e in eps]}), flush=True)

# profile one station_seeker episode (env and agent together)
agent = run_helpers.create_agent("station_seeker", env.action_space.n, observation_shape=env.observation_space.shape)
agent.set_mode(base_agent.AgentMode.EVAL)
pr = cProfile.Profile(); pr.enable(); prof_ep = episode(agent, 9000); pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(45); res["profile_cumulative"] = s.getvalue()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(30); res["profile_tottime"] = s.getvalue()
res["profile_episode"] = prof_ep
pr.dump_stats(out.replace(".json", ".prof"))
json.dump(res, open(out, "w"), indent=1)
print(res["profile_cumulative"][:6000])
