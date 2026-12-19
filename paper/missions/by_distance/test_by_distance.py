"""Tests for the targetdistance1 analysis. Run:  .venv/bin/python -m pytest paper/missions/by_distance
Score inputs here are SYNTHETIC (fixtures.py); nothing is a result."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import distance_analysis as A  # noqa: E402
import distance_build as B  # noqa: E402
import distance_geometry as G  # noqa: E402
import fixtures  # noqa: E402
import reference_draw  # noqa: E402

GEO = G.test_launches()
BAND = G.slot_band(GEO)


# ------------------------------------------------------------------------------------------ geometry


def test_replay_equals_v2_draw_on_all_384_launches():
    cfg_cls, draw, _ = reference_draw.load()
    cfg = cfg_cls()
    assert G.check_against_v2(cfg) == [], "distance_geometry.CONFIG differs from missions.PilotConfig"
    for seed in range(G.N_LAUNCHES):
        ref, mine = draw(seed, cfg), G.draw(seed)
        assert (ref.lat0, ref.lon0) == pytest.approx((mine["lat0"], mine["lon0"]), abs=1e-9)
        np.testing.assert_allclose(ref.site_lat, mine["site_lat"], atol=1e-9)
        np.testing.assert_allclose(ref.site_lon, mine["site_lon"], atol=1e-9)
        np.testing.assert_allclose(ref.windows, mine["windows"], atol=1e-9)
        np.testing.assert_allclose(np.asarray(ref.start.lat), mine["balloon_lat"], atol=1e-6)
        np.testing.assert_allclose(np.asarray(ref.start.lon), mine["balloon_lon"], atol=1e-6)


def test_test_launch_seeds_and_months():
    assert list(GEO["seeds"]) == list(range(384))
    assert [int((GEO["month"] == m).sum()) for m in range(1, 13)] == [32] * 12


def test_actual_band_counts_on_test_geometry():
    """Pinned counts of the fleet3 test launches (geometry only; no scores were read)"""
    c = G.counts(GEO)
    assert c["sites"] == [112, 986, 1419, 555] and sum(c["sites"]) == 3072
    assert c["slots"] == [448, 3944, 5676, 2220] and c["total_slots"] == 12288
    assert G.first_window_counts(GEO) == {"first": [112, 986, 1419, 555], "later": [336, 2958, 4257, 1665]}
    assert min(row[3] for row in c["sites_per_month"].values()) >= 30  # far sites in every month


def test_distance_is_to_the_nearest_initial_balloon():
    d = G.draw(7)
    manual = np.array([min(G.great_circle_km(la, lo, d["balloon_lat"], d["balloon_lon"])) for la, lo in zip(d["site_lat"], d["site_lon"])])
    np.testing.assert_allclose(d["distance_km"], manual)
    centre = G.great_circle_km(d["site_lat"], d["site_lon"], d["lat0"], d["lon0"])  # not the region centre
    assert not np.allclose(d["distance_km"], centre)
    assert d["distance_km"].max() <= centre.max() + 250.0 + 1e-6 and d["distance_km"].min() >= 0


def test_great_circle_known_values():
    assert G.great_circle_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(np.pi / 180 * G.EARTH_RADIUS_KM)
    assert G.great_circle_km(0.0, 350.0, 0.0, 10.0) == pytest.approx(20 * np.pi / 180 * G.EARTH_RADIUS_KM)  # across the date line
    assert G.great_circle_km(3.0, 40.0, 3.0, 40.0) == 0.0
    la, lo = G.offset(0.0, 100.0, 0.0, 250.0)
    assert G.great_circle_km(0.0, 100.0, la, lo) == pytest.approx(250.0, abs=1e-6)


def test_bands_are_half_open_at_the_lower_edge():
    np.testing.assert_array_equal(G.band_of([0, 49.999, 50, 149.999, 150, 249.999, 250, 400]), [0, 0, 1, 1, 2, 2, 3, 3])


def test_moving_an_edge_moves_slots():
    base = G.counts(GEO)["sites"]
    wider = G.counts(GEO, (50.0, 150.0, 240.0))["sites"]
    assert wider[3] > base[3] and wider[2] < base[2] and wider[:2] == base[:2] and sum(wider) == sum(base)


# ------------------------------------------------------------------------------------------ input checks


def _rows(**kw):
    return fixtures.synthetic_rows(GEO, **kw)


def test_loads_synthetic_rows_with_references():
    s = A.load_rows(_rows(p_drift=(0.3, 0.1, 0.05, 0.02), p_steer=(0.5, 0.2, 0.12, 0.05)), GEO)
    assert s.hits["ble"].shape == (5, 384, 8, 4) and s.hits["drift"].shape == (384, 8, 4) and s.n_seeds == 5


@pytest.mark.parametrize("break_it, message", [
    (lambda rows: rows.pop(), "missing"),
    (lambda rows: rows.append(dict(rows[0])), "twice"),
    (lambda rows: rows[0].update(hits=[[0, 1]]), "hits must be"),
    (lambda rows: rows[0].update(visits=99), "visits"),
    (lambda rows: rows[0].update(launch_seed=999), "not a test launch"),
    (lambda rows: rows[0].update(arm="mystery"), "unknown arm"),
    (lambda rows: rows[0].update(hits=[[2] * 4] * 8), "hits must be"),
])
def test_bad_rows_are_errors(break_it, message):
    rows = _rows()
    break_it(rows)
    with pytest.raises(ValueError, match=message):
        A.load_rows(rows, GEO)


def test_unpaired_training_seeds_are_an_error():
    rows = [r for r in _rows() if not (r["arm"] == "ble" and r["train_seed"] == 5)]
    with pytest.raises(ValueError, match="same training seeds"):
        A.load_rows(rows, GEO)


def test_reads_jsonl(tmp_path):
    f = tmp_path / "rows.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in _rows()) + "\n")
    assert A.load_rows(f, GEO).n_seeds == 5


# ------------------------------------------------------------------------------------------ arithmetic


def test_numerators_denominators_and_rates_by_hand():
    hits = np.zeros((1, 384, 8, 4), bool)
    hits[0, 0, 0, 0] = True  # launch 0 (month 1), site 0, window 0
    hits[0, 100, 3, 2] = True  # launch 100 (month 4)
    num, den = A.month_band_tables(hits, BAND, GEO["month"])
    assert num.sum() == 2 and den.sum() == 12288 and num.shape == (1, 12, 4) and den.shape == (12, 4)
    for launch, site, window in ((0, 0, 0), (100, 3, 2)):
        b, m = BAND[launch, site, window], GEO["month"][launch]
        assert num[0, m - 1, b] == 1
    total = num.sum(1)[0]
    np.testing.assert_allclose(A.rates(total, den.sum(0)), total / np.array(G.counts(GEO)["slots"]))


def test_point_estimate_equals_hand_calculation():
    rows = _rows(p_ble=(0.4, 0.2, 0.1, 0.05), p_cal=(0.4, 0.15, 0.1, 0.15))
    s = A.load_rows(rows, GEO)
    c = A.compare(s, GEO, n_boot=200)
    for k in range(5):
        r = {a: [s.hits[a][k][BAND == b].mean() for b in range(4)] for a in A.LEARNED}
        assert c["far_gap"]["seed_pp"][k] == pytest.approx(100 * (r["cbottle_calibrated"][3] - r["ble"][3]))
        assert c["near_gap"]["seed_pp"][k] == pytest.approx(100 * (r["cbottle_calibrated"][1] - r["ble"][1]))
        assert c["primary"]["seed_pp"][k] == pytest.approx(c["far_gap"]["seed_pp"][k] - c["near_gap"]["seed_pp"][k])
    assert c["primary"]["mean_pp"] == pytest.approx(np.mean(c["primary"]["seed_pp"]))
    assert A.overall(s, GEO)["ble"]["mean"] == pytest.approx(s.hits["ble"].mean())


def test_first_and_later_windows_partition_all_slots():
    s = A.load_rows(_rows(), GEO)
    r = A.analyse(s, GEO, n_boot=100)
    first, later, allw = (np.array(r[k]["slots"]) for k in ("first_window", "later_windows", "all_windows"))
    np.testing.assert_array_equal(first + later, allw)
    np.testing.assert_array_equal(first, G.counts(GEO)["sites"])


# ------------------------------------------------------------------------------------------ bootstrap


def test_bootstrap_matches_an_explicit_resample_loop():
    s = A.load_rows(_rows(p_cal=(0.4, 0.3, 0.2, 0.2), p_ble=(0.4, 0.2, 0.2, 0.1)), GEO)
    nc, den = A.month_band_tables(s.hits["cbottle_calibrated"], BAND, GEO["month"])
    nb, _ = A.month_band_tables(s.hits["ble"], BAND, GEO["month"])
    month_w, seed_idx = A.draws(6, 5, 12)
    got = A.bootstrap(nc, nb, den, resample=(month_w, seed_idx))
    for r in range(6):
        months = np.repeat(np.arange(12), month_w[r])  # whole months, with repetition
        d = den[months].sum(0)
        gaps = []
        for k in seed_idx[r]:
            gaps.append(100 * (nc[k][months].sum(0) / d - nb[k][months].sum(0) / d))
        g = np.mean(gaps, axis=0)
        assert got["gap"][r] == pytest.approx(g) and got["primary"][r] == pytest.approx(g[3] - g[1])


def test_months_and_seeds_are_paired_between_arms():
    """Identical arms: every draw gives exactly zero, which independent resampling of the two arms would not"""
    rows = _rows(seed=3)
    for r in rows:
        if r["arm"] == "cbottle_calibrated":
            twin = next(x for x in rows if x["arm"] == "ble" and x["train_seed"] == r["train_seed"] and x["launch_seed"] == r["launch_seed"])
            r["hits"], r["visits"] = twin["hits"], twin["visits"]
    c = A.compare(A.load_rows(rows, GEO), GEO, n_boot=500)
    assert c["primary"]["mean_pp"] == 0 and tuple(c["primary"]["ci95_pp"]) == (0.0, 0.0) and not c["far_gap_supported"]


def test_null_arms_give_an_interval_around_zero():
    c = A.compare(A.load_rows(_rows(seed=1, jitter=0.0), GEO), GEO, n_boot=2000)
    lo, hi = c["primary"]["ci95_pp"]
    assert lo < 0 < hi and not c["far_gap_supported"]


def test_a_real_far_advantage_is_supported():
    s = A.load_rows(_rows(p_ble=(0.5, 0.2, 0.15, 0.05), p_cal=(0.5, 0.2, 0.15, 0.20)), GEO)
    c = A.compare(s, GEO, n_boot=2000)
    assert c["far_gap"]["mean_pp"] == pytest.approx(15, abs=2.5) and c["far_gap"]["ci95_pp"][0] > 5 and c["far_gap_supported"]
    assert c["primary"]["ci95_pp"][0] > 5 and abs(c["near_gap"]["mean_pp"]) < 3


def test_positive_primary_without_a_far_gap_is_not_a_far_advantage():
    """Calibrated worse than BLE at near sites and equal at far sites: far minus near is positive, the far gap is not"""
    s = A.load_rows(_rows(p_ble=(0.5, 0.20, 0.15, 0.10), p_cal=(0.5, 0.05, 0.15, 0.10)), GEO)
    c = A.compare(s, GEO, n_boot=2000)
    assert c["near_gap"]["mean_pp"] < -10 and c["primary"]["mean_pp"] > 10 and c["primary"]["ci95_pp"][0] > 0
    assert abs(c["far_gap"]["mean_pp"]) < 3 and not c["far_gap_supported"]


def test_calibrated_better_at_near_sites_gives_a_negative_primary():
    s = A.load_rows(_rows(p_ble=(0.5, 0.05, 0.15, 0.10), p_cal=(0.5, 0.20, 0.15, 0.10)), GEO)
    c = A.compare(s, GEO, n_boot=2000)
    assert c["near_gap"]["mean_pp"] > 10 and c["primary"]["mean_pp"] < -10 and c["primary"]["ci95_pp"][1] < 0 and not c["far_gap_supported"]


def test_reference_interval_and_rates():
    s = A.load_rows(_rows(p_drift=(0.3, 0.1, 0.05, 0.02), p_steer=(0.5, 0.2, 0.12, 0.05)), GEO)
    c = A.compare(s, GEO, n_boot=300)
    for arm in A.REFERENCES:
        rate, ci = c["rates"][arm]["rate"], c["rates"][arm]["ci95"]
        assert all(lo <= r <= hi for r, (lo, hi) in zip(rate, ci))
    assert c["rates"]["steer"]["rate"][1] > c["rates"]["drift"]["rate"][1]


def test_sparse_cells_are_flagged():
    s = A.load_rows(_rows(p_ble=(0.5, 0.2, 0.15, 0.0), p_cal=(0.5, 0.2, 0.15, 0.0)), GEO)
    flagged = A.sparse_cells(s, GEO)
    assert flagged and all(x["band"] == "far" and x["seen"] == 0 for x in flagged) and len(flagged) == 10


def test_edge_sensitivity_covers_each_edge_both_ways():
    r = A.analyse(A.load_rows(_rows(), GEO), GEO, n_boot=200)
    assert [(x["edge_km"], x["shift_km"]) for x in r["edge_sensitivity"]] == [("50", -10.0), ("50", 10.0), ("150", -10.0), ("150", 10.0), ("250", -10.0), ("250", 10.0)]
    base = np.array(r["all_windows"]["slots"])
    far_slots = [x["slots"][3] for x in r["edge_sensitivity"] if x["edge_km"] == "250"]
    assert far_slots[0] > base[3] > far_slots[1]
    assert len(r["leave_one_month_out"]) == 12


# ------------------------------------------------------------------------------------------ build


def test_build_writes_tables_and_figure_from_synthetic_rows(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(json.dumps(r) for r in _rows(p_drift=(0.3, 0.1, 0.05, 0.02), p_steer=(0.5, 0.2, 0.12, 0.05))))
    r = B.build(rows, tmp_path / "out", n_boot=200, synthetic=True)
    assert (tmp_path / "out" / "by_distance.png").stat().st_size > 10_000 and (tmp_path / "out" / "by_distance.pdf").exists()
    text = (tmp_path / "out" / "results.md").read_text()
    assert "SYNTHETIC INPUT" in text and "far minus near (primary)" in text and "Sensitivity" in text
    assert json.loads((tmp_path / "out" / "results.json").read_text())["all_windows"]["slots"] == r["all_windows"]["slots"]


def test_geometry_command_needs_no_scores(tmp_path):
    B.main(["geometry", "--out", str(tmp_path)])
    out = json.loads((tmp_path / "geometry.json").read_text())
    assert out["sites"] == [112, 986, 1419, 555] and "slot counts" in (tmp_path / "geometry.md").read_text()


def test_site_rows():
    flights = fixtures.synthetic_rows(GEO, seeds=[1])
    rows = [dict(split="test2022", source=f["arm"], seed=1, launch_seed=i,
                 site=j, hits=h, site_hits=sum(h), nearest_start_km=GEO["distance_km"][i,j],
                 windows_hours=GEO["windows"][i,j].tolist())
            for f in flights for i in [f["launch_seed"]] for j,h in enumerate(f["hits"])]
    a, b = A.load_rows(flights, GEO), A.load_rows(reversed(rows), GEO)
    for arm in a.hits:
        np.testing.assert_array_equal(a.hits[arm], b.hits[arm])
    with pytest.raises(ValueError, match="missing"):
        A.load_rows(rows[:-1], GEO)
