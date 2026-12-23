"""Train a tiny policy, save it, load it back, and evaluate it on synthetic wind.

    python examples/train.py
"""

import balloongym as bg
from balloongym.sim.qrdqn import QRConfig
from balloongym.train import train_qrdqn

wind = bg.synthetic(hours=120, step_hours=6, levels=18, lat=(-30, 30), resolution_deg=10)
task = bg.task("station_keeping", episode_hours=6.0)
tiny = QRConfig(layers=2, hidden=32, envs=8, replay=500, warmup=64, batch=16)

params, curve = train_qrdqn(task, wind, config=tiny, steps=240, chunk=120, eval_every=240,
                            train_missions=16, valid_missions=4, log=lambda _: None)
bg.save_policy("station_tiny.npz", params)
reloaded = bg.load_policy("station_tiny.npz")

res = bg.evaluate(task, wind, "qrdqn", seeds=4, params=reloaded, qr_config=tiny)
print(f"saved and evaluated tiny QR-DQN: mean={bg.summary(res['score'])['mean']:.3f}, val={curve[-1]['validation_twr50']:.3f}")
