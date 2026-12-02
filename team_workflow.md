# Three-person workflow and storage contract

## GitHub (canonical project source)

```text
hotpot-rl/
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/
│   └── v1_defaults.json
├── docs/
│   ├── simulator_spec.md       # frozen business/environment rules
│   └── team_workflow.md        # roles, output schema, workflow
├── src/hotpot_rl/
│   ├── __init__.py
│   ├── env.py                  # ONE shared environment, no teammate-specific copies
│   ├── baselines.py            # fixed, threshold, demand aware
│   ├── callbacks.py            # per-episode export
│   ├── evaluation.py           # seeded common test runner
│   └── train.py                # three algorithm configurations
├── notebooks/
│   ├── 00_validate_and_baselines.ipynb
│   ├── 01_train_dqn.ipynb
│   ├── 02_train_ppo.ipynb
│   ├── 03_train_a2c.ipynb
│   └── 04_compare_models.ipynb
└── tests/
    └── test_simulator.py
```

Do NOT duplicate `env.py` in three notebooks. Assign one teammate each to DQN/PPO/A2C, but review simulator/config changes as a team. Merge one frozen v1 code revision before comparing results.

## Google Drive (canonical outputs, not source code)

```text
MyDrive/HotpotRL_shared/
├── setup/
│   └── hotpot_rl_v1.zip         # identical bootstrap snapshot in every Colab
├── runs/
│   ├── baselines/v1/
│   │   ├── baselines_heldout.csv
│   │   └── traces/
│   ├── dqn/<run_id>/
│   │   ├── run_config.json
│   │   ├── training_episodes.csv
│   │   ├── final_model.zip
│   │   ├── best_model.zip
│   │   ├── selected_model.zip
│   │   ├── selected_checkpoint.txt
│   │   ├── heldout_evaluation.csv
│   │   ├── scenario_summary.csv
│   │   ├── validation/
│   │   ├── tensorboard/
│   │   └── traces/
│   ├── ppo/<run_id>/         # same layout as dqn
│   └── a2c/<run_id>/         # same layout as dqn
├── comparison/v1/
│   ├── all_heldout_episodes.csv
│   ├── overall_summary.csv
│   ├── scenario_summary.csv
│   └── selected_runs.json
└── ui_exports/                # curated CSVs and model copies for Streamlit
```

Never overwrite previous experiment runs. Preserve a run's `run_config.json` and `selected_checkpoint.txt` with all metrics and checkpoints. Avoid keeping private API tokens, service credentials or personal transaction data in GitHub.

## Responsibilities

**Environment owner / integrator:** maintain `env.py`, business assumptions, baseline evaluation, inventory accounting tests, common metrics, and final results comparison. Freeze simulator before final training.

**DQN owner:** train DQN, log epsilon, learning curve, TD loss, validation selection and held-out metrics. Q(s,a) vector demo, NOT a tabular Q-table.

**PPO owner:** train PPO, log policy/value loss, approx KL, clipping fraction, entropy, validation selection and held-out metrics.

**A2C owner:** train A2C, log policy/value loss, entropy, validation selection and held-out metrics.

**Streamlit owner (later):** consumes saved `selected_model.zip` and `heldout_evaluation.csv` plus simulator trace exports. Frontend can be developed independently after the input/output contract is frozen. It must not reimplement simulation rules separately.

## Step-by-step launch sequence

1. Agree on v1 assumptions and freeze the documented configuration.
2. Upload `hotpot_rl_v1.zip` into Drive once.
3. Open/run `00_validate_and_baselines.ipynb`; fix test and logic failures first.
4. Open the three model notebooks in separate Colab sessions. Team members train their assigned models on the same shared snapshot and initial 48,000-step budget.
5. Each notebook records learning metrics and saves model checkpoint(s) to its own Drive run folder.
6. Select checkpoint through validation; do not use final held-out results for parameter selection.
7. After all three finish, run `04_compare_models.ipynb` for common-seed comparison against fixed/threshold/demand-aware baselines.
8. If initial models are poor, perform a small, controlled hyperparameter sweep on validation. Tune all three reasonably on comparable budgets for a fair Part A comparison; then focus deeper refinement on shortlisted model(s) for Part B. Preserve both before/after results.
9. Choose final model(s) for deployment/demo, export CSVs and checkpoints for Streamlit.
10. Use the same trained models for deterministic inference in UI; show recorded learning insights rather than attempting to retrain models from UI clicks.

## Prototype layout concept

**Tab 1: Restaurant Day Simulator**
- Model selector (DQN/PPO/A2C + optional heuristic), scenario selector and fixed test seed.
- Day timeline showing 15-minute arrivals and decisions; ready stock, WIP, waiting queue, occupancy, served, abandoned and capacity-rejected counters.
- End of day summary and a natural-language explanation of what was and was not counted as waste.

**Tab 2: Model Comparison**
- Same test dataset: cards for mean waste, waste rate, admitted service rate, total arrival coverage, wait, ingredient abandonment, capacity rejections and reward.
- Per-scenario bar charts, distributions (box plots), waste-vs-service scatter, multiple seeds/mean±SD. Include baseline strategies.
- Explain that validation selects checkpoints; test data supports final performance claims.

**Tab 3: Training Insights**
- Shared rolling reward over episodes and loss/entropy diagnostics from TensorBoard.
- DQN: epsilon trajectory, TD loss, a sample state's neural Q-value vector.
- PPO: approximate KL divergence, clip fraction, policy/value loss and entropy.
- A2C: policy/value loss, entropy and advantage-learning interpretation (if available in logs).
- Do not show a Q-table for DQN and do not pretend reward weights themselves are learned.

## Metrics: shared CSV schema

Common per-episode fields: `scenario`, `seed`, `strategy`, `total_arrivals`, `capacity_rejected`, `admitted`, `served`, `ingredient_abandoned`, `unfulfilled_at_close`, `ready_shortage_arrivals`, `ready_shortage_rate`, `service_rate`, `arrival_coverage_rate`, `total_lost_sales`, `average_served_wait_minutes`, `p95_served_wait_minutes`, `total_waiting_customer_minutes`, `average_satisfaction`, `opening_ready_sets`, `started_sets`, `wasted_sets`, `waste_rate`, `action_capped_count`, `cumulative_reward`.

This is a v1 contract; if it changes, all teammates must pull/reinstall the new revision and clearly label the new environment version in result comparisons. DO NOT compare model performance across incompatible simulator versions.
