"""Verified v1.5 development outputs bundled for offline replay."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data" / "audit_bundle.zip"

@lru_cache(maxsize=10)
def audit_table(name: str) -> pd.DataFrame:
    allowed = {"controller_scorecard.csv", "scenario_scorecard.csv", "episode_results.csv",
               "minute_playback.csv", "customer_patience_playback.csv",
               "customer_events_playback.csv", "decision_ledger.csv"}
    if name not in allowed:
        raise ValueError(f"Unapproved audit dataset: {name}")
    with ZipFile(AUDIT) as z:
        return pd.read_csv(BytesIO(z.read(name)))

@lru_cache(maxsize=1)
def training_episodes() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "training_episodes.csv")

@lru_cache(maxsize=1)
def dqn_q_audit() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "dqn_late_q_audit.csv")

@lru_cache(maxsize=50)
def replay_day(controller: str, scenario: str):
    filters = {"controller": controller, "scenario": scenario, "seed": 3000}
    out = {}
    for label, name in [
        ("timeline", "minute_playback.csv"),
        ("customers", "customer_patience_playback.csv"),
        ("events", "customer_events_playback.csv"),
        ("decisions", "decision_ledger.csv"),
    ]:
        df = audit_table(name)
        df = df.loc[(df.controller == filters["controller"]) &
                    (df.scenario == filters["scenario"]) &
                    (df.seed == filters["seed"])].copy()
        out[label] = df.sort_values("minute" if label != "decisions" else "decision_minute")
    day = audit_table("episode_results.csv")
    out["summary"] = day.loc[(day.controller == controller) &
                             (day.scenario == scenario) & (day.seed == 3000)].iloc[0].to_dict()
    return out


def clock_label(minute: int) -> str:
    total = 600 + int(minute)
    return f"{total//60:02d}:{total%60:02d}"
