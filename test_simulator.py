import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from hotpot_rl import HotpotEnv, HotpotConfig
from hotpot_rl.evaluation import evaluate_policy


def test_gymnasium_api():
    check_env(HotpotEnv(scenario="weekday"), skip_render_check=True)


def test_48_steps_end_naturally():
    env = HotpotEnv(scenario="surge")
    obs, info = env.reset(seed=42)
    assert obs.shape == (13,)
    for i in range(48):
        obs, reward, terminated, truncated, info = env.step(3)
        assert not truncated
        assert terminated == (i == 47)
    s = info["episode_summary"]
    assert s["admitted"] + s["capacity_rejected"] == s["total_arrivals"]
    assert s["admitted"] == s["served"] + s["ingredient_abandoned"] + s["unfulfilled_at_close"]
    assert s["opening_ready_sets"] + s["started_sets"] == s["served"] + s["wasted_sets"]
    assert s["wasted_sets"] >= 0


def test_reproducible_arrival_tape():
    a = HotpotEnv(scenario="surge")
    b = HotpotEnv(scenario="surge")
    a.reset(seed=9000)
    b.reset(seed=9000)
    assert a.arrival_schedule == b.arrival_schedule
    for _ in range(48):
        r1 = a.step(0)
        r2 = b.step(0)
        assert np.allclose(r1[0], r2[0])
        assert r1[1:] == r2[1:]


def test_unlimited_raw_but_finite_preparation_and_storage():
    env = HotpotEnv(scenario="weekday")
    env.reset(seed=1)
    assert env._max_legal_action() <= 8
    env.step(8)
    assert env.started_sets <= 8
    assert env.ready + len(env.wip) <= env.cfg.reserved_storage_capacity
    assert env.action_masks().shape == (9,)
    assert env.action_masks()[0]


def test_policy_evaluation_schema():
    df = evaluate_policy("never_prepare", lambda obs, env: 0,
                         seeds=[101], scenarios=["weekday"])
    assert len(df) == 1
    assert "wasted_sets" in df.columns
    assert "service_rate" in df.columns


def test_no_observed_future_arrival_information():
    env = HotpotEnv(scenario="surge")
    env.reset(seed=10)
    assert env.recent_arrivals == []
    assert env._get_obs()[-2] == 0  # surge is hidden, weekday indicators only
    assert env._get_obs()[-1] == 0
