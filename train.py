"""Single reproducible training entrypoint, used by all three Colab notebooks."""
from pathlib import Path
import json
import shutil
from datetime import datetime, timezone
from dataclasses import asdict
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.monitor import Monitor
from .env import HotpotEnv, HotpotConfig
from .callbacks import EpisodeCSVCallback
from .evaluation import evaluate_sb3


HYPERPARAMETERS = {
    "dqn": dict(learning_rate=1e-4, gamma=0.995, buffer_size=50_000,
                learning_starts=1000, batch_size=64, train_freq=4,
                gradient_steps=1, target_update_interval=2000,
                exploration_initial_eps=1.0, exploration_final_eps=0.05,
                exploration_fraction=0.5),
    "ppo": dict(learning_rate=3e-4, gamma=0.995, n_steps=256,
                batch_size=64, n_epochs=10, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.01),
    "a2c": dict(learning_rate=7e-4, gamma=0.995, n_steps=48,
                gae_lambda=0.95, ent_coef=0.01),
}
ALGORITHMS = {"dqn": DQN, "ppo": PPO, "a2c": A2C}


def train(algorithm, drive_root, total_timesteps=48_000, seed=42, learning_rate=None,
          evaluation_seeds=range(9000, 9020), run_label=None):
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Algorithm must be one of {list(ALGORITHMS)}")
    root = Path(drive_root)
    date_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = run_label or f"{algorithm}_s{seed}_{date_id}"
    run_dir = root / "runs" / algorithm / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = run_dir / "tensorboard"

    params = dict(HYPERPARAMETERS[algorithm])
    if learning_rate is not None:
        params["learning_rate"] = float(learning_rate)
    cfg = HotpotConfig()
    (run_dir / "run_config.json").write_text(json.dumps({
        "algorithm": algorithm, "seed": seed, "total_timesteps": total_timesteps,
        "hyperparameters": params, "environment": asdict(cfg),
        "scenario_train": "random", "evaluation_seeds": list(evaluation_seeds),
    }, indent=2))

    train_env = Monitor(HotpotEnv(cfg, scenario="random"))
    train_env.reset(seed=seed)
    eval_env = Monitor(HotpotEnv(cfg, scenario="random"))
    eval_env.reset(seed=seed + 101)
    model = ALGORITHMS[algorithm](
        "MlpPolicy", train_env, verbose=1, seed=seed, device="cpu",
        tensorboard_log=str(tb_dir), policy_kwargs=dict(net_arch=[64, 64]),
        **params,
    )
    callbacks = CallbackList([
        EpisodeCSVCallback(run_dir / "training_episodes.csv"),
        EvalCallback(eval_env, best_model_save_path=str(run_dir),
                     log_path=str(run_dir / "validation"),
                     eval_freq=4800, n_eval_episodes=10,
                     deterministic=True, verbose=0),
    ])
    model.learn(total_timesteps=total_timesteps, callback=callbacks,
                tb_log_name=f"{algorithm}_seed{seed}")
    model.save(str(run_dir / "final_model.zip"))
    # Select checkpoint on VALIDATION reward only, not on held-out test metrics.
    best_path = run_dir / "best_model.zip"
    chosen_path = best_path if best_path.exists() else run_dir / "final_model.zip"
    shutil.copyfile(chosen_path, run_dir / "selected_model.zip")
    selected_model = ALGORITHMS[algorithm].load(str(chosen_path), device="cpu")
    (run_dir / "selected_checkpoint.txt").write_text(chosen_path.name)
    final_results = evaluate_sb3(algorithm, selected_model, seeds=list(evaluation_seeds),
                                 trace_dir=run_dir / "traces")
    final_results.to_csv(run_dir / "heldout_evaluation.csv", index=False)
    print("\nTraining and evaluation outputs saved to:", run_dir)
    return model, final_results, run_dir
