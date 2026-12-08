"""Fresh, real v1.5 simulator rollout using the original saved SB3 model.

The trained policy is NOT updated. The late-stop rule is implemented outside it.
No post-hoc rewriting of logged observations or rewards occurs.
"""
from functools import lru_cache
from pathlib import Path
import pandas as pd
from potprep.data import ROOT, clock_label
from potprep_sim.env import HotpotConfig, HotpotEnv

CFG = HotpotConfig()

class PlaybackEnv(HotpotEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.minute_snapshots = []
        self.customer_patience_rows = []

    def _minute_tick(self, minute):
        super()._minute_tick(minute)
        self.minute_snapshots.append({
            "minute": int(minute), "clock": clock_label(minute),
            "ready_sets": int(self.ready), "wip_sets": int(len(self.wip)),
            "waiting_customers": int(len(self.waiting)), "dining_customers": int(len(self.dining)),
            "admitted_total": int(self.admitted), "served_total": int(self.served),
            "abandoned_total": int(self.ingredient_abandoned),
            "capacity_rejected_total": int(self.capacity_rejected),
            "started_sets_total": int(self.started_sets),
            "arrivals_last15": int(sum(minute-15 < m <= minute for m in self.recent_arrivals)),
            "wip_due_next15": int(sum(end <= minute + 15 for end in self.wip))
        })
        for guest in self.waiting:
            waited = max(0, int(minute - guest["arrival"]))
            patience = int(guest["patience"])
            remaining = max(0, patience - waited)
            self.customer_patience_rows.append({
                "minute": int(minute), "customer_id": int(guest["customer_id"]),
                "arrival_minute": int(guest["arrival"]),
                "waited_minutes": waited, "patience_minutes": patience,
                "patience_remaining_minutes": remaining,
                "patience_fraction": remaining/max(1, patience),
            })

@lru_cache(maxsize=3)
def load_model(algorithm: str):
    # Import on demand. Built-in archive replay works without model inference.
    from stable_baselines3 import DQN, PPO, A2C
    classes = {"DQN": DQN, "PPO": PPO, "A2C": A2C}
    if algorithm not in classes:
        raise ValueError(algorithm)
    path = ROOT / "models" / f"{algorithm.lower()}_selected.zip"
    return classes[algorithm].load(str(path), device="cpu")


def simulate_day(algorithm: str, scenario: str, seed: int, supervision: str):
    if scenario not in ("weekday", "weekend", "holiday", "surge", "drop"):
        raise ValueError("Unexpected scenario")
    if supervision not in ("pure", "late_stop"):
        raise ValueError("Unexpected supervision mode")
    if not (3000 <= int(seed) <= 3019):
        raise ValueError("The public demo uses development seeds 3000–3019 only.")
    model = None if algorithm == "Cutoff" else load_model(algorithm)
    env = PlaybackEnv(CFG, scenario=scenario)
    obs, _ = env.reset(seed=int(seed))
    steps = []
    for step in range(CFG.decision_steps):
        minute = int(env.minute)
        raw = (8 if env.minute < 615 else 0) if model is None else int(model.predict(obs, deterministic=True)[0])
        action = int(raw)
        reason = "none"
        if model is not None and supervision == "late_stop":
            if minute >= CFG.final_admission_minute and not env.waiting and raw > 0:
                action = 0
                reason = "late_stop"
        before = {
            "ready_before": env.ready, "wip_before": len(env.wip),
            "waiting_before": len(env.waiting), "dining_before": len(env.dining)
        }
        obs, reward, done, truncated, info = env.step(action)
        steps.append({
            "minute": minute, "decision_minute": minute,
            "decision_clock": clock_label(minute), "step": step+1,
            "raw_policy_action": raw, "requested_action": action,
            "executed_action": int(info["executed_action"]),
            "legal_action_max": int(info["legal_action_max"]),
            "override_reason": reason, "was_overridden": int(action != raw),
            "interval_reward": float(reward), "reward_preparation": info["reward_preparation"],
            "reward_served": info["reward_served"], "reward_wait": info["reward_wait"],
            "reward_abandon": info["reward_abandon"], "reward_close": info["reward_close"],
            "cumulative_reward": info["cumulative_reward"], **before,
            "ready_after": info["ready_sets"], "wip_after": info["wip_sets"],
            "waiting_after": info["waiting_customers"],
        })
        if done or truncated:
            break
    summary = dict(info["episode_summary"])
    summary["daily_waste_rate"] = summary["waste_rate"]
    summary["late_stop_interventions"] = sum(x["was_overridden"] for x in steps)
    return {
        "timeline": pd.DataFrame(env.minute_snapshots),
        "customers": pd.DataFrame(env.customer_patience_rows, columns=[
            "minute", "customer_id", "arrival_minute", "waited_minutes", "patience_minutes",
            "patience_remaining_minutes", "patience_fraction"]),
        "events": pd.DataFrame(env.customer_events).assign(
            clock=lambda df: df["minute"].map(clock_label)
        ),
        "decisions": pd.DataFrame(steps),
        "summary": summary,
    }


def inspect_action_values(algorithm: str, scenario: str, seed: int, decision_step: int, supervision: str):
    """Optional per-state trained-network insight, never presented as a training update."""
    if algorithm == "Cutoff":
        raise ValueError("Cutoff baseline has no trained Q-values or policy network.")
    import numpy as np
    import torch
    model = load_model(algorithm)
    env = HotpotEnv(CFG, scenario=scenario)
    obs, _ = env.reset(seed=int(seed))
    for i in range(max(0, min(int(decision_step), 48))):
        raw = int(model.predict(obs, deterministic=True)[0])
        action = 0 if (supervision == "late_stop" and env.minute >= CFG.final_admission_minute and not env.waiting) else raw
        obs, _, done, _, _ = env.step(action)
        if done: break
    with torch.no_grad():
        tensor = torch.as_tensor(obs.reshape(1, -1), dtype=torch.float32, device=model.device)
        if algorithm == "DQN":
            values = model.policy.q_net(tensor).cpu().numpy().ravel().tolist()
            label = "Predicted action Q-values"
        else:
            distribution = model.policy.get_distribution(tensor)
            values = distribution.distribution.probs.cpu().numpy().ravel().tolist()
            label = "Policy action probabilities"
    return label, values, env.minute
