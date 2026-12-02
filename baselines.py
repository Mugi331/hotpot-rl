"""Rule-based policies run on precisely the same simulator as DRL policies."""
from .env import HotpotEnv


def fixed_schedule(obs, env: HotpotEnv) -> int:
    """No feedback from inventory/demand; fixed actions by hour."""
    hour = env.cfg.opening_hour + (env.minute // 60)
    return 5 if hour in (10, 11, 12, 13, 17, 18, 19, 20) else 2


def threshold(obs, env: HotpotEnv) -> int:
    """Replenish when ready+pipeline is below 8 complete sets."""
    return max(0, min(env.cfg.max_action_sets, 8 - (env.ready + len(env.wip))))


def demand_aware(obs, env: HotpotEnv) -> int:
    """Use realised arrivals in prior 60 minutes, NOT future arrivals."""
    observed = sum(minute > env.minute - 60 for minute in env.recent_arrivals)
    demand_per_15 = observed / 4.0
    target = min(env.cfg.reserved_storage_capacity,
                 max(5, round(2.2 * demand_per_15)))
    return max(0, min(env.cfg.max_action_sets, target - env.ready - len(env.wip)))


BASELINES = {"fixed_schedule": fixed_schedule,
             "threshold": threshold,
             "demand_aware": demand_aware}
