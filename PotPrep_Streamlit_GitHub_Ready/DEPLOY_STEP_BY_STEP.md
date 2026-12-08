# 🍲 PotPrep: GitHub → Streamlit Community Cloud

## Step 0 · Download and unzip

Download **PotPrep_Streamlit_GitHub_Ready.zip** and choose **Extract All** (Windows) / **Extract**.

**Very important:** upload the **extracted files**, not the ZIP alone. GitHub must show `app.py` and `requirements.txt` on the repository's **top level**. Do not leave them nested under an extra `potprep_streamlit` folder.

You should see these at the root:

- `app.py` (**entrypoint; required**)
- `requirements.txt` (**dependencies; required**)
- `potprep/`, `potprep_sim/` (**code folders; required**)
- `assets/`, `models/`, `data/` (**visuals and real pretrained results; required**)
- `.streamlit/config.toml` (**styling; recommended**)
- `README.md` and `DEPLOY_STEP_BY_STEP.md` (**documentation**)

## Step 1 · Create a GitHub repository

1. Open **https://github.com/new** and sign in.
2. Repository name: `potprep-streamlit`.
3. Set it to **Public** if you're happy showing your project code and non-sensitive development logs publicly. Private repositories may also work with a connected eligible Streamlit account.
4. Click **Create repository**. No README needs to be generated because ours is included.

## Step 2 · Upload the extracted project

1. On the new repo page, click **Add file → Upload files** (or the upload-existing-files link on an empty repo).
2. In Windows File Explorer, open the **extracted package folder**.
3. Select **all files and folders inside the folder**, including `.streamlit`, and drag them onto GitHub's upload area. GitHub supports drag-and-drop of folders. If your browser does not preserve the nested folders, use **GitHub Desktop** or upload folders individually while preserving their paths.
4. Wait until every item is listed, then click **Commit changes**.
5. Confirm the GitHub landing page shows `app.py`, `requirements.txt`, and `data`, `models`, `potprep`, `potprep_sim` folders. **Do not rename `app.py`.**

Each supplied file is smaller than GitHub's 25 MiB per-file web-upload limit.

## Step 3 · Deploy Streamlit

1. Open **https://share.streamlit.io**.
2. Sign in with your GitHub account; grant repository access if prompted.
3. Click **Create app** → **Yup, I have an app**.
4. Repository: choose `YOUR_GITHUB_USERNAME/potprep-streamlit`.
5. Branch: `main`.
6. Main file path: `app.py`.
7. Choose a unique app URL, e.g. `potprep-demo.streamlit.app` if it is available.
8. In **Advanced settings**, choose **Python 3.12**. No secrets are required.
9. Click **Deploy**.

The first installation may spend time downloading PyTorch; don't assume it is broken just because the dependency installation isn't instant. Read the deployment logs if a build fails.

## Step 4 · Verify the deployed app

Use this smoke-check checklist:

- [ ] PotPrep logo and creamy colours appear.
- [ ] Default controller is **PPO + Late-stop** (not pure PPO).
- [ ] `Weekday` archive replay opens without error.
- [ ] Timeline slider can move from **09:30 to 22:00**.
- [ ] Clicking Play advances time and customer queue/patience bars update.
- [ ] Changing scenario to **surge** updates customer arrivals and waiting times.
- [ ] Changing model to DQN/A2C updates its archived replay.
- [ ] The three decision quantities (raw, approved, executed) appear.
- [ ] Performance tab shows **100-day development** scorecards.
- [ ] Training tab shows real reward/waste/fulfilment learning curves.
- [ ] Optional: switch to **Generate fresh day**, choose seed 3001, click Generate, and check new simulation output.

## Troubleshooting

**"ModuleNotFoundError"**: verify `requirements.txt` is in the GitHub repository root next to `app.py` and deployment Python is 3.12. Commit any edits and restart/reboot the app.

**"File not found: data/audit_bundle.zip" or missing logo**: you uploaded only the ZIP or missed subfolders. Upload the extracted folder *contents* again, retaining paths.

**PyTorch build/runtime uses too much memory / app over limits**: Community Cloud has resource limits. For a lighter presentation-only deployment:

1. Copy the contents of `requirements-lite.txt` over `requirements.txt` in GitHub.
2. Redeploy/reboot. The whole *verified audit replay*, all three models' historical comparison charts and training histories still work because they're precomputed.
3. **Fresh model simulation** and the **Inspect trained policy** button will not work in lite mode; use archive replay for your presentation.

(Alternatively, keep the full repo as-is and try the full app on your local computer.)

**No customer patience bars on a particular day/time**: that means the real simulator logged *no waiting customers at that moment*. Choose the **surge** scenario or scrub around lunch time. Don't fabricate guests just to fill the dashboard.

**"Why doesn't waste update until closing?"**: prepared sets that remain at 22:00 are counted as end-of-day waste. It's measured at closing, not charged a second time when discarded.

**"Why does a saved model still ask for extra late preparation?"**: the agent is unmodified. The independent late-stop supervisor can override it. Check the three values in the Decision Centre.

**"Why does A2C fail the 90% requirement?"**: its measured worst scenario fulfilment is low even when it meets the waste threshold. The dashboard reflects the experiment honestly.

## References (official)

- GitHub: https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository
- Streamlit deployment: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- Community Cloud Python/dependencies: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- Streamlit resource limits: https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app
