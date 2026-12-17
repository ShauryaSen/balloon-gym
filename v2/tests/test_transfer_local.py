"""Local-patch training on a tiny synthetic pair: a BLE-shaped record set and a global ERA5-shaped record."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from balloongym import make_task
from balloongym.sim import qrdqn, station_env
from balloongym.sim.dynamics import State
from balloongym.wind import Wind
from balloongym.env import StationEnv
from scripts import transfer_local as local
from scripts.evaluate import load_params
from scripts.transfer_eval import load_policy

ALT = local.ALTITUDE_KM[::-1]  # records list altitude top down
LAT = local.OFFSETS_KM / local.KM_PER_DEG
LON = 180 + local.OFFSETS_KM / local.KM_PER_DEG


def ble_record_set(root, east=(5.0, -5.0), variant="ble-env"):
    hours = np.arange(-24.0, 61.0, 6.0)
    segments = []
    for seed, speed in enumerate(east):
        u = np.full((15, 18, 21, 21), speed, np.float32)
        u[(hours < 0) | (hours > 48)] = 150.0  # must never be read
        fields = dict(u=u, v=np.zeros_like(u), hours=hours, altitude_km=ALT, latitude=LAT, longitude=LON,
                      source=json.dumps(dict(variant=variant)))
        if variant == "ble-env":
            fields.update(forecast_u=u - 1, forecast_v=fields["v"])
        np.savez(root / f"{seed}.npz", **fields)
        segments.append(dict(file=f"{seed}.npz", seed=seed))
    path = root / "manifest.json"
    path.write_text(json.dumps(dict(source="ble_env" if variant == "ble-env" else "ble_vae", segments=segments)))
    return path


def global_record(path, year, frames=41):
    """u = hour + level index, v = latitude: linear, so bilinear cuts are exact"""
    hours = np.arange(frames) * 6.0
    lat = np.arange(-25.0, 26.0)
    shape = (frames, 18, len(lat), 360)
    u = np.broadcast_to((hours / 6)[:, None, None, None] + np.arange(18)[None, :, None, None], shape)
    v = np.broadcast_to(lat[None, None, :, None], shape)
    np.savez(path, u=u.astype(np.float16), v=v.astype(np.float16), hours=hours, altitude_km=ALT, latitude=lat,
             longitude=np.arange(360), source="ERA5", start_time=f"{year}-07-16")
    return path


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    root = tmp_path_factory.mktemp("local")
    (root / "ble").mkdir()
    return dict(ble=ble_record_set(root / "ble"), train=global_record(root / "era5_2019.npz", 2019),
                valid=global_record(root / "era5_2021.npz", 2021, frames=15))


def test_both_sources_give_the_same_frame(records):
    ble, _ = local.ble_patches(records["ble"], 2)
    era, entries = local.era5_patches([records["train"]], 2, 0)
    for a, b in zip(jax.tree.leaves(ble), jax.tree.leaves(era)):
        assert a.shape == b.shape and a.dtype == b.dtype
    np.testing.assert_array_equal(ble.truth.lat, era.truth.lat)
    assert ble.truth.uv.shape == (2, 9, 18, 21, 21, 2)
    np.testing.assert_array_equal(np.unique(ble.truth.uv[..., 0]), [-5, 5])  # no frame outside 0..48 h
    np.testing.assert_array_equal(np.unique(ble.earlier.uv[..., 0]), [-6, 4])  # BLE's own forecast
    for n, e in enumerate(entries):
        assert e["start_hours"] >= 24 and abs(e["centre_lat"]) <= 10
        # u = frame + level (bottom level is the record's level 17 after the flip)
        np.testing.assert_allclose(era.truth.uv[n, 0, 0, 0, 0, 0], e["first_frame"] + 17, atol=1e-4)
        np.testing.assert_allclose(era.truth.uv[n, ..., 0] - era.earlier.uv[n, ..., 0], 4, atol=1e-4)  # 24 h of frames
        np.testing.assert_allclose(era.truth.uv[n, 3, 2, :, 7, 1], e["centre_lat"] + LAT, atol=1e-2)
    again = local.era5_patches([records["train"]], 2, 0)[1]
    assert again == entries


def test_refusals(records, tmp_path):
    with pytest.raises(ValueError, match="ble-env"):
        local.ble_patches(ble_record_set(tmp_path, variant="vae"), 1)
    with pytest.raises(ValueError, match="has 2 records"):
        local.ble_patches(records["ble"], 3)
    with pytest.raises(ValueError, match="reserved year"):
        local.era5_patches([records["valid"]], 1, 0)


def test_step_reads_its_own_patch_and_truncates_at_the_edge(records):
    patches, _ = local.ble_patches(records["ble"], 2)
    first = Wind(*(local.one(field, 0) for field in patches))
    env = StationEnv.build(make_task("station_keeping"), first).config._replace(sigma=3.2)
    m = local.patch_missions(2)
    for patch, sign in ((0, 1), (1, -1)):
        start = State(*(f[patch] for f in m.start))
        s = local.reset(env, start, m.station_lat[patch], m.station_lon[patch])
        s2, obs, _, done = local.env_step(env, *patches, s, station_env.STAY)
        same = station_env.env_step(env, local.one(patches.truth, patch), local.one(patches.earlier, patch), s.env, station_env.STAY)
        np.testing.assert_array_equal(obs, same[1])
        assert not done and np.sign(s2.balloon.lon - 180) == sign
        near = s.env._replace(balloon=s.env.balloon._replace(lon=jnp.float32(180 + sign * 4.49)))
        s3, _, _, done = local.env_step(env, *patches, local.LocalState(near, s.patch), station_env.STAY)
        assert done and s3.balloon.lon == patches.truth.lon[-1 if sign > 0 else 0]


def test_exits_end_training_episodes_and_are_counted(records, tmp_path):
    fast, _ = local.ble_patches(ble_record_set(tmp_path, east=(60.0, -60.0)), 2)  # out of the box in 46 steps
    valid = local.RecordSet([records["valid"]])
    c = qrdqn.QRConfig(envs=4, batch=4, hidden=16, layers=2, replay=640, warmup=1, n_step=2, explore_episodes=0.0)
    saved = {}
    curve = local.train_local(make_task("station_keeping", n_moves=64), fast, valid, c, seed=1, steps=64, chunk=32,
                              eval_every=64, valid_missions=2, log=lambda _: None, checkpoint=saved.__setitem__)
    assert set(saved) == {"best", "last"}
    assert sum(r["box_exits"] for r in curve) == 4
    assert sum(r["episode_ends"] for r in curve) == 4
    assert local.qrdqn.env is station_env  # the shared trainer is untouched


@pytest.mark.parametrize("source", ["ble", "era5"])
def test_cli_checkpoints_load_in_the_evaluator(records, tmp_path, monkeypatch, source):
    monkeypatch.setattr(local, "SETUP_C", local.SETUP_C._replace(envs=4, batch=4, replay=64, warmup=1))
    out = tmp_path / "run"
    data = ["--ble-manifest", str(records["ble"])] if source == "ble" else ["--train", str(records["train"])]
    local.main(["--source", source, *data, "--valid", str(records["valid"]), "--seed", "1", "--out", str(out),
                "--patches", "2", "--steps", "8", "--chunk", "4", "--eval-every", "8", "--valid-missions", "2"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["sigma_ms"] == 3.2 and manifest["valid"][0]["launch_seeds"] == [200_000, 200_001]
    assert json.loads((out / "trained.json").read_text())["source"] == f"{source}_local"
    assert load_params(str(out / "params_best.npz"))[0][0][0].shape == (112, 256)
    template = jax.eval_shape(lambda k: qrdqn.init_params(k, 112, local.SETUP_C), jax.random.key(0))
    load_policy(str(out / "params_best.npz"), template)
