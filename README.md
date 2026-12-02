# Hotpot-RL: reproducible mini-hotpot advance-preparation simulation

This is a **starter v1 implementation** of a Gymnasium environment, three SB3 training notebooks, rule-based baselines and shared evaluation exports. Read [`docs/simulator_spec.md`](docs/simulator_spec.md) before modifying code.

## Sharing and Colab setup (for three team members)

1. Download the release ZIP `hotpot_rl_v1.zip` and upload it to **My Drive / HotpotRL_shared / setup / hotpot_rl_v1.zip**.
2. Open any notebook in `notebooks/` using Colab (upload it if necessary). Each notebook mounts Drive, unpacks the same code ZIP to its own runtime, installs the project, and runs the designated experiment.
3. Assign one teammate each to the DQN, PPO and A2C notebooks. They should all use the **same shared ZIP**, config version, training timesteps, seed and held-out evaluation seeds.
4. All output folders under `HotpotRL_shared/runs/<algorithm>/<run_id>/` include the model, best checkpoint, training episode CSV, TensorBoard log, 100 held-out test episodes and scenario traces. Keep the `run_config.json` with each model.
5. Run `notebooks/00_validate_and_baselines.ipynb` **first**, before launching three model training sessions. The comparison notebook collects all final held-out CSVs.

### GitHub vs Drive

- **GitHub is the source of truth for CODE and config:** `src/`, `tests/`, `notebooks/`, `docs/`, `configs/`, `pyproject.toml`. Review changes through branches/pull requests.
- **Drive is the source of truth for TRAINING OUTPUTS:** models, CSV, TensorBoard runs, plots and shared result tables. Do not commit model checkpoints or training datasets to GitHub.
- This v1 ZIP is a convenient shared snapshot; after creating your GitHub repository, substitute cloning that pinned commit in the first cell of every notebook.

## Local quick start

```bash
python -m pip install -e .
python -m pytest -q
```

For one cheap simulator trial:

```python
from hotpot_rl import HotpotEnv
env = HotpotEnv(scenario="weekday")
obs, info = env.reset(seed=42)
while True:
    obs, reward, terminated, truncated, info = env.step(3)
    if terminated or truncated:
        print(info["episode_summary"])
        break
```

**Caveat:** This starter bundle was assembled without an installed Gymnasium/SB3 runtime available for end-to-end execution. Its syntax and underlying simulation accounting can be independently checked, but teammates must run `00_validate_and_baselines.ipynb` in Colab and resolve any environment compatibility issues **before using the outputs academically**. No trained models or empirical results are included.
