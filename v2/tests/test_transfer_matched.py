"""The matched BLE / ERA5 comparison on tiny synthetic records: same error in both arms, no hidden history."""
import json

import jax
import numpy as np
import pytest

from balloongym.sim import station_env
from balloongym.sim import qrdqn
from scripts import transfer_local as local
from scripts import transfer_matched as matched
from scripts import transfer_matched_check as check
from scripts.transfer_eval import load_policy

ALT = local.ALTITUDE_KM[::-1]  # records list altitude top down


def ble_set(root, count=3, variant="vae", forecast=False):
    hours = np.arange(-24.0, 61.0, 6.0)
    segments = []
    for seed in range(count):
        u = np.full((15, 18, 21, 21), seed + 1.0, np.float32)
        u[(hours < 0) | (hours > 48)] = 150.0  # mirrored and reflected frames: must never be read
        fields = dict(u=u, v=np.zeros_like(u), hours=hours, altitude_km=ALT, latitude=matched.LATITUDE,
                      longitude=matched.LONGITUDE, source=json.dumps(dict(variant=variant)))
        if forecast:
            fields.update(forecast_u=u, forecast_v=u)
        np.savez(root / f"{seed}.npz", **fields)
        segments.append(dict(file=f"{seed}.npz", seed=seed))
    path = root / "manifest.json"
    path.write_text(json.dumps(dict(source="ble_" + variant.replace("-", "_").split("_")[-1], segments=segments)))
    return path


def global_record(path, stamp, frames=41):
    hours = np.arange(frames) * 6.0
    lat = np.arange(-25.0, 26.0)
    shape = (frames, 18, len(lat), 360)
    u = np.broadcast_to((hours / 6)[:, None, None, None] / 4 + int(stamp[5:7]), shape)
    v = np.broadcast_to(lat[None, None, :, None] / 10, shape)
    np.savez(path, u=u.astype(np.float16), v=v.astype(np.float16), hours=hours, altitude_km=ALT, latitude=lat,
             longitude=np.arange(360), source="ERA5", start_time=f"{stamp}-16T00:00:00")
    return path


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("matched")
    (root / "ble").mkdir()
    ble = ble_set(root / "ble")
    era5 = [global_record(root / f"era5_{m}.npz", m) for m in matched.WINDOWS]
    valid = global_record(root / "era5_2021.npz", "2021-07", frames=15)
    matched.build(ble, era5[::-1], root / "built", count=3)
    return dict(root=root, ble=ble, era5=era5, valid=valid, built=root / "built")


def test_both_arms_carry_the_same_error(data):
    ble, manifest = matched.load_arm(data["built"], "ble")
    era, _ = matched.load_arm(data["built"], "era5")
    error = matched.forecast_errors(3, 0)
    for arm in (ble, era):
        np.testing.assert_allclose(np.asarray(arm.truth.uv - arm.earlier.uv), error, atol=1e-4)
        for a, b in zip(arm.truth[:4], ble.earlier[:4]):
            np.testing.assert_array_equal(a, b)
    assert not np.allclose(error[0], error[1])
    np.testing.assert_array_equal(np.unique(ble.truth.uv[..., 0]), [1, 2, 3])  # hours 0 to 48 only
    assert sorted(e["record"] for e in manifest["train"]["era5"]) == [0, 1, 2]  # one patch per window
    for source in matched.SOURCES:
        checks = manifest["checks"][source]
        assert checks["forecast_minus_shared_error_max_ms"] < 1e-4
        assert 0 <= checks["coast_box_exit_fraction"] <= 1


def test_error_does_not_depend_on_the_count_or_the_winds(data):
    np.testing.assert_array_equal(matched.forecast_errors(2, 0), matched.forecast_errors(3, 0)[:2])
    assert not np.allclose(matched.forecast_errors(1, 1), matched.forecast_errors(1, 0))


def test_error_has_the_kernels_size_and_correlations():
    c = matched.error_checks(matched.forecast_errors(64, 0))
    assert c["rms_ms"] == pytest.approx(3.2, rel=0.08)
    np.testing.assert_allclose(c["rms_u_v_ms"], 3.2, rtol=0.1)
    np.testing.assert_allclose(c["rms_by_hour_ms"], 3.2, rtol=0.12)
    for name in ("corr_6h", "corr_250km_east", "corr_one_level"):
        assert c[name] == pytest.approx(c[name + "_kernel"], abs=0.05), name


def test_coast_exit_detects_a_fast_patch():
    calm = np.zeros((2, *matched.SHAPE), np.float32)
    calm[1, ..., 0] = 10.0  # 1,728 km in 48 h
    assert matched.coast_exit_fraction(calm) == 0.5


def test_refusals(data, tmp_path):
    with pytest.raises(ValueError, match="vae records"):
        matched.ble_truth(ble_set(tmp_path, variant="ble-env"), 1)
    with pytest.raises(ValueError, match="noise-free"):
        matched.ble_truth(ble_set(tmp_path, forecast=True), 1)
    with pytest.raises(ValueError, match="need 4"):
        matched.ble_truth(data["ble"], 4)
    with pytest.raises(ValueError, match="windows"):
        matched.era5_truth(data["era5"][:2] + [data["valid"]], 3, 0)
    with pytest.raises(ValueError, match="divide equally"):
        matched.era5_truth(data["era5"], 4, 0)
    with pytest.raises(ValueError, match="overwrite"):
        matched.build(data["ble"], data["era5"], data["built"], count=3)


@pytest.mark.parametrize("source", matched.SOURCES)
def test_cli_checkpoints_load_in_the_evaluator(data, tmp_path, monkeypatch, source):
    monkeypatch.setattr(local, "SETUP_C", local.SETUP_C._replace(envs=4, batch=4, replay=64, warmup=1))
    out = tmp_path / "run"
    matched.main(["train", "--data", str(data["built"]), "--source", source, "--valid", str(data["valid"]), "--seed", "1",
                  "--out", str(out), "--steps", "8", "--chunk", "4", "--eval-every", "8", "--valid-missions", "2"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["sigma_ms"] == 3.2 and manifest["valid"][0]["launch_seeds"] == [200_000, 200_001]
    assert json.loads((out / "trained.json").read_text())["source"] == f"{source}_matched"
    template = jax.eval_shape(lambda k: qrdqn.init_params(k, station_env.obs_size(18), local.SETUP_C), jax.random.key(0))
    load_policy(str(out / "params_best.npz"), template)


def test_pair_checks_on_the_built_set(data):
    report = check.check(data["built"])
    assert report["error"]["patches"] == 3 and max(report["error"]["max_departure_ms"].values()) < 1e-4
    for source in matched.SOURCES:
        assert 0 <= report["coast"][source]["box_exits"] <= 3


def test_drift_truncates_only_at_the_edge():
    calm = np.zeros((2, *matched.SHAPE), np.float32)
    calm[1, ..., 0] = 10.0
    report = check.drift(local.stack(calm, calm))
    assert report["box_exits"] == 1 and report["median_exit_hour"] == pytest.approx(13.9, abs=0.2)
