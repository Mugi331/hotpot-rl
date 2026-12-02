"""Matched-seed evaluation / exports for models and conventional baselines."""
from pathlib import Path
import pandas as pd
from .env import HotpotEnv, SCENARIOS
from .baselines import BASELINES


def evaluate_policy(name, policy, seeds=range(9000, 9020), scenarios=SCENARIOS,
                    trace_dir=None):
    """policy(obs, env) -> int. Exactly the same arrival tapes are used per seed."""
    rows = []
    if trace_dir is not None:
        Path(trace_dir).mkdir(parents=True, exist_ok=True)
    for scenario in scenarios:
        for seed in seeds:
            env = HotpotEnv(scenario=scenario)
            obs, _ = env.reset(seed=int(seed))
            while True:
                action = int(policy(obs, env))
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            rows.append({"strategy": name, "seed": int(seed),
                         **info["episode_summary"]})
            if trace_dir is not None and int(seed) == int(list(seeds)[0]):
                pd.DataFrame(env.records).to_csv(
                    Path(trace_dir) / f"{name}_{scenario}_seed{seed}_trace.csv", index=False)
                pd.DataFrame(env.customer_events).to_csv(
                    Path(trace_dir) / f"{name}_{scenario}_seed{seed}_customers.csv", index=False)
    return pd.DataFrame(rows)


def evaluate_sb3(name, model, **kwargs):
    def infer(obs, env):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return evaluate_policy(name, infer, **kwargs)


def evaluate_baselines(**kwargs):
    return pd.concat([evaluate_policy(k, v, **kwargs)
                      for k, v in BASELINES.items()], ignore_index=True)
