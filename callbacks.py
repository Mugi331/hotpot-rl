"""Separate episode-level metrics from machine-learning-specific TensorBoard logs."""
import csv
from pathlib import Path
from stable_baselines3.common.callbacks import BaseCallback


class EpisodeCSVCallback(BaseCallback):
    def __init__(self, filepath, verbose=0):
        super().__init__(verbose)
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.columns = None
        self.episodes = 0

    def _on_step(self):
        for info in self.locals.get("infos", []):
            if "episode_summary" not in info:
                continue
            self.episodes += 1
            row = {"training_timesteps": self.num_timesteps,
                   "training_episode": self.episodes,
                   **info["episode_summary"]}
            if hasattr(self.model, "exploration_rate"):
                row["dqn_epsilon"] = float(self.model.exploration_rate)
            if self.columns is None:
                self.columns = list(row)
                with self.filepath.open("w", newline="") as f:
                    csv.DictWriter(f, fieldnames=self.columns).writeheader()
            with self.filepath.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.columns,
                                        extrasaction="ignore")
                writer.writerow(row)
        return True
