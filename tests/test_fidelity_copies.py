from balloon_sim.fidelity import ON_COPIES, copy_kernel, readings_on_cells, split_copy


def test_copy_names_split_into_name_and_size():
    assert split_copy("simplex@3.5") == ("simplex", 3.5)
    assert split_copy("levels:3") == ("levels:3", 0.0)
    assert copy_kernel("gp_ble@0.5") == "results/copy-kernels/gp_ble-0.5.json"


def test_readings_on_flies_every_reported_copy_once_per_seed():
    assert len(ON_COPIES) == 6 + 5 + 3 + 20 and len(set(ON_COPIES)) == len(ON_COPIES)
    cells = readings_on_cells((0, 1))
    assert len(cells) == 2 * len(ON_COPIES) and all(c.arm == "readings_on" and c.controller == "mpc" for c in cells)
