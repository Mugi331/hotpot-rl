# 🍲 PotPrep
**Prep smarter. Waste less.**  
RL-assisted mini-hotpot preparation simulator · Streamlit community-cloud prototype.

> **Simulation, not real production deployment.** Restaurant sensor values, customer events, and patience bars come from verified PotPrep v1.5 simulation logs, not hardware. Trained checkpoints were produced in Google Colab. The Late-Stop supervisor is an explicit business rule, **not a rule learned by the agent**.

## 🚀 Easiest way to deploy

See **[DEPLOY_STEP_BY_STEP.md](DEPLOY_STEP_BY_STEP.md)** for every click.

1. Unzip the provided PotPrep GitHub package locally.
2. Make a new GitHub repository named `potprep-streamlit`.
3. Inside GitHub's **Add file → Upload files**, drag the **contents of the extracted package**. Do not upload only the ZIP. Preserve subfolders (including `.streamlit`).
4. Visit **https://share.streamlit.io**, log in with GitHub, choose **Create app** and select your repository and `app.py` on branch `main`.
5. In **Advanced settings**, choose **Python 3.12**; click **Deploy**.

No API token or Google Drive connection is needed; the pretrained model files and recorded audit datasets are included.

## 🌸 What's inside

| Screen | What you can demonstrate |
|---|---|
| 🏡 Restaurant Dashboard | Scrub or auto-play a real v1.5 simulated day. View inventory, WIP, queue, dining, patience countdowns, new customer events, raw RL request, supervisor approval, and actual sets started. |
| 📊 Model Performance | Compare actual 100-day **development** evaluation metrics for pure and rule-assisted DQN/PPO/A2C plus the cutoff baseline. Check ≤10% mean daily waste and ≥90% fulfilment **in each scenario**. |
| 🧠 Training Insights | Plot real 1,000-ish-episode training histories, rewards, waste/fulfilment trends, DQN epsilon and stored Q-audit values; view action requests of PPO/A2C. Inspect trained-network Q-values/probabilities at a chosen fresh simulator state. |

Use the sidebar to switch algorithm, operating mode, demand scenario, and archive vs fresh simulation source.

### Data modes

**Verified audit replay (default)**: Instant; authentic minute-level event logs for scenario/seed 3000. No model inference or training. Auto-play moves through 750 recorded minute snapshots (9:30 AM pre-opening through 10:00 PM closing). The 10:00 PM closing waste is computed from the episode summary.

**Generate fresh day**: Re-runs the original v1.5 environment with the **saved neural-network weights** (DQN/PPO/A2C), or a cutoff rule baseline, and the explicit late-stop supervisor if enabled. Restricted to development seeds **3000–3019**. Requires the Stable-Baselines3 and PyTorch dependencies specified in `requirements.txt`. No training takes place in the Streamlit application.

### Late-stop supervisor

```
if simulated_time >= 21:00 and waiting_customer_count == 0:
    approved_preparation_quantity = 0
else:
    approved_preparation_quantity = raw_agent_request

executed_quantity = min(approved_preparation_quantity, physical_kitchen_capacity)
```

The dashboard records all three: **raw → approved → actually started**. When the supervisor activates, call the result a *rule-assisted RL controller*. For evaluation, pure and hybrid runs stay separate.

## 📁 Repository structure

```
app.py                         # Streamlit application: 3 screens, playback controls
potprep/data.py                # Archive reading, metrics & training logs
potprep/simulation.py          # Saved-model inference + real environment rollouts
potprep_sim/env.py             # ORIGINAL frozen PotPrep v1.5 simulator, unchanged
potprep_sim/baselines.py       # Original baseline rules
models/                       # DQN / PPO / A2C selected SB3 checkpoints
assets/                       # Your supplied PotPrep branding and logo
data/audit_bundle.zip          # Verified 04A minute/customer/decision logs & scores
<data/training_episodes.csv>   # Genuine training-episode logs (no invented curves)
data/dqn_late_q_audit.csv       # DQN 01F Q-value audit for visualization
.streamlit/config.toml         # Pastel theme
requirements.txt               # Full version including saved-model inference
requirements-lite.txt          # OPTIONAL emergency replay-only dependency set
DEPLOY_STEP_BY_STEP.md         # Detailed beginner deployment guide
```

## 🖥️ Run locally

With Python 3.12:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Streamlit starts a local app, usually at `http://localhost:8501`.

## ⚠️ Important academic boundaries

- PotPrep uses a *simulation* of customer arrivals, patience and dining lengths. No production-grade sensor device is connected; no real customer records.
- The exact physical source file, model checkpoints and audit outputs were taken from the user's original v1.5 experiment. Numerical charts are development results; **held-out test seeds 9000–9019 are intentionally excluded**.
- Customer patience range is **20–35 minutes**; last admission 21:00; closing 22:00; lead time 20 min; actions every 15 min (pre-opening batch at 09:30).
- Goal thresholds are applied to **evaluation**; they do not modify the original reward coefficients.
- Training rewards/episode statistics are authentic. Per-gradient weight deltas, PPO KL, actor/critic losses weren't recorded and are intentionally *not* synthesized.
- Repository includes saved SB3 model files so fresh inference is available on systems with sufficient RAM. Community Cloud may have tighter resource limits; see the fallback instructions.
- This app makes no promise of accuracy outside simulated assumptions and is not an autonomous restaurant deployment.

## Acknowledgement

PotPrep, its logo, simulator and training outputs are supplied by the project team. UI packaged for research presentation, with a playful cream/paprika/veggie palette.
