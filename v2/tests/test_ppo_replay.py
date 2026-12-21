"""Station PPO action holds are part of the policy, not encoded in its weights."""
import json

import pytest

from scripts.transfer_eval_ppo import replay_config


def test_recover_repeat_from_checkpoint_dir(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"repeat": 10}))
    args = ["--manifest", "records.json", "--policy", f"s1={tmp_path}/params_best.npz"]
    cfg, _, remaining = replay_config(args)
    assert cfg.repeat == 10 and args == remaining


def test_missing_config_requires_explicit_path(tmp_path):
    args = ["--manifest", "records.json", "--policy", f"s1={tmp_path}/params_best.npz"]
    with pytest.raises(SystemExit):
        replay_config(args)
    cfg = tmp_path / "saved.json"
    cfg.write_text('{"repeat": 10}')
    assert replay_config([*args, "--ppo-config", str(cfg)])[0].repeat == 10
    (tmp_path / "config.json").write_text('{"repeat": 1}')
    with pytest.raises(SystemExit):
        replay_config([*args, "--ppo-config", str(cfg)])


@pytest.mark.parametrize("fields", [{}, {"repeat": True}, {"repeat": 0}, {"repeat": 7}, {"repeat": -1}])
def test_invalid_repeat_cannot_shorten_flight(tmp_path, fields):
    (tmp_path / "config.json").write_text(json.dumps(fields))
    with pytest.raises(SystemExit):
        replay_config(["--manifest=data.json", f"--policy=s1={tmp_path}/params_best.npz"])
