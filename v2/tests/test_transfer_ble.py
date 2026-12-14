"""The BLE adapter against BLE itself. Skips outside the environment scripts/transfer_ble.py's run line builds:

uv run --offline --no-project --python 3.14 --with flax==0.12.10 --with jax==0.11.2 --with jaxlib==0.11.2 \
    --with numpy==2.5.4 --with scipy==1.18.1 --with opensimplex==0.3 --with pytest python -m pytest tests/test_transfer_ble.py
"""

import datetime as dt
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("flax")
pytest.importorskip("scipy")
opensimplex = pytest.importorskip("opensimplex")

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = runpy.run_path(str(ROOT / "scripts" / "transfer_ble.py"))
if not hasattr(opensimplex.OpenSimplex, "noise4d"):
    pytest.skip("BLE's noise needs opensimplex 0.3", allow_module_level=True)
if not (ADAPTER["DEFAULT_REPO"] / "balloon_learning_environment" / "models" / "offlineskies22_decoder.msgpack").is_file():
    pytest.skip("no local BLE checkout", allow_module_level=True)

HOURS, PRESSURE_PA, sample = ADAPTER["HOURS"], ADAPTER["PRESSURE_PA"], ADAPTER["sample"]


def at(hour):
    return int(np.flatnonzero(HOURS == hour)[0])


@pytest.fixture(scope="module")
def ble():
    modules = ADAPTER["load_ble"](ADAPTER["DEFAULT_REPO"])
    return modules, ADAPTER["wind_field"](modules)


@pytest.fixture(scope="module")
def records(ble):
    return {variant: sample(*ble, 0, variant) for variant in ADAPTER["VARIANTS"]}


def test_levels_are_the_eighteen_and_inside_bles_pressures():
    assert len(ADAPTER["ALTITUDE_KM"]) == 18
    assert np.all(np.diff(ADAPTER["ALTITUDE_KM"]) < 0)  # top down, as the ERA5 records list them
    assert 5000 < PRESSURE_PA.min() < PRESSURE_PA.max() < 14000  # nothing is clipped


def test_vae_record_is_the_decoder_output(ble, records):
    """Decoded here without BLE's wind field classes: pins x to longitude, y to latitude and pressure to height"""
    import flax
    import jax

    modules, _ = ble
    params = flax.serialization.msgpack_restore(modules.weights.read_bytes())
    latents = jax.random.normal(jax.random.split(jax.random.PRNGKey(0))[1], (64,))  # WindField.reset's forecast key
    raw = np.asarray(modules.vae.Decoder().apply(params, latents))  # (x, y, pressure, time, uv)
    native_pa = np.linspace(5000, 14000, 10)
    r = records["vae"]
    for t, hour in enumerate(range(0, 49, 6)):
        for i, j in ((0, 0), (20, 3), (7, 15), (10, 10)):  # x index, y index
            for c, name in enumerate("uv"):
                np.testing.assert_allclose(r[name][at(hour), :, j, i], np.interp(PRESSURE_PA, native_pa, raw[i, j, :, t, c]), atol=1e-4)
    assert "forecast_u" not in r


def test_times_outside_bles_48_hours_are_reflections(records):
    u = records["vae"]["u"]
    np.testing.assert_array_equal(u[at(-12)], u[at(12)])  # ours
    np.testing.assert_array_equal(u[at(60)], u[at(36)])  # BLE's
    assert HOURS[-1] - HOURS[0] >= 84  # what train.train_transfer asks of a record


def test_ble_env_truth_is_bles_ground_truth(ble, records):
    import jax

    modules, field = ble
    vae, env = records["vae"], records["ble-env"]
    for c in "uv":
        np.testing.assert_array_equal(env[f"forecast_{c}"], vae[c])
    field.reset(jax.random.PRNGKey(0), dt.datetime(2000, 1, 1))
    km = np.linspace(-500, 500, 21)
    for hour, level, j, i in ((0, 0, 0, 0), (18, 9, 4, 17), (48, 17, 20, 20)):
        w = field.get_ground_truth(modules.units.Distance(km=km[i]), modules.units.Distance(km=km[j]), float(PRESSURE_PA[level]),
                                   dt.timedelta(hours=hour))
        np.testing.assert_allclose([env["u"][at(hour), level, j, i], env["v"][at(hour), level, j, i]], [w.u.mps, w.v.mps], atol=1e-4)
    assert np.abs(env["u"] - env["forecast_u"]).max() > 0.1


def test_seed_fixes_the_field(ble, records):
    again, other = sample(*ble, 0, "vae"), sample(*ble, 1, "vae")
    np.testing.assert_array_equal(again["u"], records["vae"]["u"])
    assert np.abs(other["u"] - again["u"]).mean() > 0.5


def test_the_simulator_reads_the_record(records, tmp_path):
    sim = runpy.run_path(str(ROOT / "balloongym" / "sim" / "wind.py"))
    r = records["vae"]
    np.savez(tmp_path / "ble.npz", **r)
    field = sim["load_record"](str(tmp_path / "ble.npz"))
    assert not sim["is_global"](field.lon)
    assert field.uv.shape == (len(HOURS), 18, 21, 21, 2)  # no seam column: the box is not tiled
    assert np.all(np.diff(field.altitude_km) > 0)
    got = sim["wind_at"](field, r["latitude"][13], r["longitude"][6], r["altitude_km"][4], 24.0)
    np.testing.assert_allclose(got, [r["u"][at(24), 4, 13, 6], r["v"][at(24), 4, 13, 6]], atol=0.05)
    np.testing.assert_allclose(r["latitude"][[0, -1]], [-4.497, 4.497], atol=1e-3)


def test_build_writes_a_manifest_and_never_overwrites(tmp_path):
    manifest = json.loads(ADAPTER["build"](tmp_path, [3], "vae").read_text())
    assert manifest["source"] == "ble_vae"
    assert [s["seed"] for s in manifest["segments"]] == [3]
    with np.load(tmp_path / manifest["segments"][0]["file"]) as r:
        assert json.loads(str(r["source"]))["weights_sha256"] == manifest["ble"]["weights_sha256"]
    with pytest.raises(SystemExit, match="refusing"):
        ADAPTER["build"](tmp_path, [3], "vae")
    with pytest.raises(ValueError, match="distinct"):
        ADAPTER["build"](tmp_path, [4, 4], "vae")
