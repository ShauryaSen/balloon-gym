"""Selection weather and repeatable station-keeping training."""
import functools
import json
import operator

import jax
import numpy as np
import pytest

from balloongym import make_task, synthetic
from balloongym.env import StationEnv, missions_for
from balloongym.sim import qrdqn
from balloongym.train import train_transfer, transfer_seeds
from scripts import transfer_train as cli
from scripts.evaluate import load_params


def test_common_panel_is_disjoint_and_contiguous():
    train = transfer_seeds(100_000, 2048, 12)
    val = transfer_seeds(200_000, 128, 12)
    assert functools.reduce(operator.iadd, train, []) == list(range(100_000, 102_048))
    assert functools.reduce(operator.iadd, val, []) == list(range(200_000, 200_128))
    assert [len(group) for group in val] == [11] * 8 + [10] * 4
    with pytest.raises(ValueError):
        transfer_seeds(0, 2, 3)


def test_transfer_uses_separate_validation_and_counts_every_step():
    # Give validation wind a strong eastward drift that moves balloons outside 50 km.
    task = make_task("station_keeping", n_moves=8)
    c = qrdqn.QRConfig(envs=4, batch=4, hidden=16, layers=2, replay=64, warmup=1, n_step=2)
    first, second, valid = [synthetic(seed=i, hours=90, levels=4, resolution_deg=20) for i in range(3)]
    valid = jax.tree.map(lambda x: x + 100 if x.ndim == 5 else x, valid)
    saved = {}
    best, curve = train_transfer(task, [first, second], [valid], c, seed=2, steps=17, chunk=4, eval_every=8,
                                 train_missions=4, valid_missions=2, log=lambda _: None, checkpoint=saved.__setitem__)
    assert [r["vector_steps"] for r in curve] == [4, 8, 12, 16, 17]
    assert curve[-1]["transitions"] == 68
    assert {curve[0]["record_index"], curve[2]["record_index"]} == {0, 1}
    assert curve[0]["record_index"] == curve[1]["record_index"]
    assert set(saved) == {"best", "last"}
    assert saved["best"] is best
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(best), jax.tree.leaves(saved["last"])))
    m = missions_for(task, valid, [200_000, 200_001])
    direct = qrdqn.evaluate(best, c, StationEnv.build(task, valid).config._replace(sigma=3.2), *valid, m)
    assert np.all(np.asarray(direct) < 1)
    assert curve[1]["validation_by_launch"] == direct.tolist()
    assert curve[-1]["validation_twr50"] == float(np.mean(direct))


def _axes(path, year):
    np.savez(path, hours=np.arange(0, 241, 6), latitude=np.arange(-30, 31), longitude=np.arange(360),
             altitude_km=np.linspace(14.3, 20.2, 18), source="ERA5", start_time=f"{year}-07-16")


def test_refuse_train_validation_leak(tmp_path):
    val = tmp_path / "renamed.npz"
    _axes(val, 2021)
    with pytest.raises(ValueError, match="reserved year"):
        cli.describe(val, False)
    with pytest.raises(SystemExit):
        cli.main(["--source", "era5", "--seed", "1", "--out", str(tmp_path / "out"),
                  "--train", str(val), "--valid", str(val)])
    _axes(val, 2022)
    with pytest.raises(ValueError, match="validation requires"):
        cli.describe(val, True)


def test_cli_saves_loadable_checkpoints(tmp_path, monkeypatch):
    paths = [tmp_path / f"{y}.npz" for y in [2019, 2021]]
    for path in paths:
        _axes(path, path.stem)
    out = tmp_path / "out"

    def run(task, training, validation, config, **kwargs):
        assert training.paths == paths[:1] and validation.paths == paths[1:]
        params = qrdqn.init_params(jax.random.key(7), 112, config)
        kwargs["checkpoint"]("best", params)
        kwargs["checkpoint"]("last", params)
        row = {"vector_steps": 8, "transitions": 1024, "validation_twr50": 0.25, "record_index": 0}
        kwargs["log"](row)
        return params, [row]

    monkeypatch.setattr(cli, "train_transfer", run)
    args = ["--source", "era5", "--seed", "1", "--out", str(out), "--train", str(paths[0]),
            "--valid", str(paths[1]), "--steps", "8"]
    cli.main(args)
    for name in ["best", "last"]:
        assert load_params(str(out / f"params_{name}.npz"))[0][0][0].shape == (112, 256)
    assert json.loads((out / "trained.json").read_text())["best_twr50"] == 0.25
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["sigma_ms"] == 3.2
    assert manifest["valid"][0]["launch_seeds"] == list(range(200_000, 200_128))
    with pytest.raises(SystemExit):
        cli.main(args)
