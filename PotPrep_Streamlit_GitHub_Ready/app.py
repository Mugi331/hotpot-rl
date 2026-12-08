"""PotPrep • RL-assisted mini-hotpot ingredient preparation dashboard.

Run: streamlit run app.py
Data: authentic v1.5 development audit + saved trained models.
This is a simulation replay and demonstration, NOT real restaurant sensor integration.
"""
from __future__ import annotations
import html
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from potprep.data import ROOT, audit_table, training_episodes, dqn_q_audit, replay_day, clock_label

STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;500;600;700;800;900&display=swap');
html,body,[class*='css'],[data-testid='stApp'],[data-testid='stSidebar'] { font-family:'Nunito',sans-serif; }
[data-testid='stAppViewContainer'] {background:linear-gradient(135deg,#FFF9F1 0%,#FFF4EC 57%,#FFF9F4 100%);}
[data-testid='stHeader'] {background:rgba(255,249,241,.94);}
[data-testid='stSidebar'] {background:#FFF0E3;border-right:1px solid #F3D7C7;}
.block-container {padding-top:1.2rem;max-width:1440px;padding-bottom:2.5rem;}
h1,h2,h3 {color:#743E2D !important;font-family:'Nunito',sans-serif !important;font-weight:900 !important;}
p,li {color:#755A50;}
div[data-testid='stMetric'] {background:#fffefd;border:1px solid #F3DBCB;border-radius:17px;padding:16px;}
.stButton>button {border-radius:14px!important;border:1px solid #EBC9B2!important;background:#FFF9F3!important;color:#754434!important;font-weight:800!important;}
.stButton>button:hover {border-color:#E68A58!important;background:#FFEFDF!important;color:#A95132!important;}
button[kind='primary'] {background:#E68A58!important;color:white!important;border-color:#E68A58!important;}
[data-testid='stVerticalBlockBorderWrapper'] {border-radius:18px;}
hr {border-color:#EED6C6;}
.pot-kicker {color:#BC795B;font-size:12px;letter-spacing:2px;font-weight:900;text-transform:uppercase;}
.pot-title {font-size:clamp(27px,3vw,38px);font-weight:900;letter-spacing:-1px;color:#743E2D;line-height:1.2;margin:5px 0;}
.pot-sub {font-size:14px;color:#99786B;margin-top:4px;}
.pot-card {background:#FFFDFC;border:1px solid #F0DBCB;border-radius:19px; padding:17px 19px;box-shadow:0 6px 22px rgba(118,69,44,.045);margin-bottom:10px;}
.pot-metric-label {color:#927567;font-size:12px;font-weight:800;letter-spacing:.4px;}
.pot-metric-value {font-size:33px;color:#743E2D;font-weight:900;line-height:1.18;margin-top:5px;}
.pot-metric-note {color:#A1887D;font-size:11px;margin-top:7px;}
.pot-chip {display:inline-block;padding:6px 11px;border-radius:20px;background:#FFF0D9;color:#975D3A;font-size:12px;font-weight:800;margin:2px 5px 2px 0;}
.pot-chip.green {background:#EDF4E4;color:#60834C;}.pot-chip.pink {background:#FCE3DD;color:#B96D5E;}
.pot-chip.brown {background:#F2E3DA;color:#87553F;}
.pot-banner {border-radius:19px;padding:15px 18px;background:linear-gradient(110deg,#FFE6D2,#FFF4E6 63%,#F2F0DB);border:1px solid #F5D7BC;color:#754532;margin-bottom:14px;}
.pot-banner strong {color:#743E2D;}
.section-title {font-weight:900;color:#743E2D;font-size:18px;margin:12px 0 10px;}
.pat-row {background:#FFFDFC;border:1px solid #F2E1D6;border-radius:13px;padding:10px 13px;margin:6px 0;}
.pat-head {display:flex;justify-content:space-between;align-items:center;font-weight:800;font-size:12px;color:#744D3B;}
.pat-track {height:11px;background:#F3EAE3;border-radius:100px;margin-top:8px;overflow:hidden;}
.pat-fill {height:100%;border-radius:100px;position:relative;transition:width .35s ease-out;background:linear-gradient(90deg,#A4C184,#89A767);}
.pat-fill:after {content:'';position:absolute;inset:0;background:linear-gradient(90deg,transparent,rgba(255,255,255,.34),transparent);animation:simmer 2.2s linear infinite;}
@keyframes simmer {from {transform:translateX(-100%);} to {transform:translateX(100%);}}
.event-entry {padding:9px 12px;margin:6px 0;background:#FFFDFC;border:1px solid #F3E0D2;border-radius:12px;color:#755447;font-size:12px;}
.event-time {display:inline-block;font-weight:900;color:#D38053;margin-right:8px;}
.pot-footer {font-size:11px;color:#A38C80;text-align:center;padding:20px 4px 5px;}
@media(max-width:800px){.block-container {padding:12px 14px!important;} .pot-metric-value{font-size:26px;}}
</style>
"""
PALETTE = ["#E68A58", "#91AE71", "#743E2D", "#F6B3A1", "#B58B7F", "#E8B55F"]
SCENARIOS = ["weekday", "weekend", "holiday", "surge", "drop"]
SCENARIO_LABELS = {"weekday":"🌤️ Weekday", "weekend":"🧺 Weekend", "holiday":"🎉 Public holiday",
                   "surge":"🔥 Unexpected surge", "drop":"🍃 Unexpected drop"}
CONTROLLER_LABELS = {"DQN_pure":"DQN · Pure RL", "PPO_pure":"PPO · Pure RL", "A2C_pure":"A2C · Pure RL",
 "DQN_late_stop":"DQN · Supervised", "PPO_late_stop":"PPO · Supervised", "A2C_late_stop":"A2C · Supervised",
 "DQN_late_stop_surge":"DQN · Late-stop + surge rule", "PPO_late_stop_surge":"PPO · Late-stop + surge rule",
 "A2C_late_stop_surge":"A2C · Late-stop + surge rule", "Cutoff_20_15":"Fixed cutoff · Baseline"}
EVENT_EMOJI = {"admitted":"👋", "waiting_for_ingredients":"⌛", "served":"🍲",
               "finished_dining":"🌸", "ingredient_abandoned":"💔", "capacity_rejected":"🚫",
               "unfulfilled_at_close":"🌙"}

st.set_page_config(page_title="PotPrep | Prep smarter. Waste less.", page_icon="🍲", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(STYLES, unsafe_allow_html=True)


def chip(text: str, cls: str = "") -> str:
    return f'<span class="pot-chip {cls}">{html.escape(str(text))}</span>'


def metric_card(label: str, value, note="", symbol="🍲"):
    st.markdown(f'<div class="pot-card"><div class="pot-metric-label">{symbol} {html.escape(label)}</div>'
                f'<div class="pot-metric-value">{html.escape(str(value))}</div>'
                f'<div class="pot-metric-note">{html.escape(str(note))}</div></div>',unsafe_allow_html=True)


def show_patience(rows: pd.DataFrame, minute: int):
    active = rows.loc[rows.minute == minute].sort_values("patience_fraction") if len(rows) else pd.DataFrame()
    if active.empty:
        st.markdown('<div class="pot-card">🌷 No customers currently waiting for ingredient sets.</div>',unsafe_allow_html=True)
        return
    snippets=[]
    for _, r in active.iterrows():
        frac = max(0., min(1., float(r["patience_fraction"])))
        color = "#E58F7C" if frac < .25 else ("#E6B35E" if frac < .5 else "#91AE71")
        snippets.append(f'<div class="pat-row"><div class="pat-head"><span>🧍 Guest #{int(r["customer_id"]):03d} · waiting {int(r["waited_minutes"])} min</span>'
                        f'<span>{int(r["patience_remaining_minutes"])} min left · {frac:.0%}</span></div>'
                        f'<div class="pat-track"><div class="pat-fill" style="width:{frac*100:.2f}%;background:linear-gradient(90deg,{color},#F2C49E);"></div></div></div>')
    st.markdown(''.join(snippets[:8]),unsafe_allow_html=True)
    if len(snippets)>8:
        with st.expander(f"View all {len(snippets)} waiting customers"):
            st.markdown(''.join(snippets[8:]),unsafe_allow_html=True)


def format_event(row):
    ev = str(row["event"])
    label = ev.replace("_", " ").title()
    cid = int(row["customer_id"]) if pd.notna(row.get("customer_id")) else 0
    return (f'<div class="event-entry"><span class="event-time">{html.escape(str(row.get("clock",clock_label(row["minute"]))))}</span>'
            f'{EVENT_EMOJI.get(ev,"🌱")} Customer #{cid:03d} · {html.escape(label)}</div>')


def build_line_chart(frame: pd.DataFrame, now: int):
    plot = frame.loc[(frame.minute>=max(-30,now-150))&(frame.minute<=now)]
    if plot.empty: return
    fig=go.Figure()
    for col,label,color in [("ready_sets","Ready sets",PALETTE[0]),("wip_sets","In preparation",PALETTE[1]),
                            ("waiting_customers","Waiting guests",PALETTE[3])]:
        fig.add_trace(go.Scatter(x=plot.minute.map(clock_label),y=plot[col],name=label,
                                 mode="lines",line={"color":color,"width":3},hovertemplate="%{x} · %{y}<extra></extra>"))
    fig.update_layout(height=235,margin=dict(l=5,r=5,t=13,b=3),paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#835C49",size=11),
                      legend=dict(orientation="h",y=1.18,x=0),xaxis_title=None,yaxis_title="Sets / guests",
                      xaxis=dict(showgrid=False),yaxis=dict(gridcolor="#F4E2D7"))
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})


def configure_sidebar():
    with st.sidebar:
        st.image(str(ROOT / "assets" / "potprep_logo.webp"),use_container_width=True)
        st.markdown('<div style="text-align:center;font-size:11px;color:#987566;margin-top:-14px">🍃 Your little smart kitchen</div>',unsafe_allow_html=True)
        st.divider()
        st.markdown('#### 🍲 Restaurant controller')
        algorithm = st.selectbox("AI model", ["PPO","DQN","A2C","Cutoff"],format_func=lambda x:{
            "PPO":"🌸 PPO", "DQN":"🥕 DQN", "A2C":"🌱 A2C", "Cutoff":"🍯 Rule baseline"}[x])
        supervision = st.radio("Operation mode",["late_stop","pure"],
            format_func=lambda x:"🛡️ Late-stop supervisor" if x=="late_stop" else "🧠 Pure RL (research)",
            disabled=(algorithm=="Cutoff"),help="The supervisor overrides positive requests after 9 PM when the queue is empty.")
        scenario=st.selectbox("Demand scenario",SCENARIOS,format_func=lambda x:SCENARIO_LABELS[x])
        st.divider()
        st.markdown('#### 📹 Simulation source')
        source=st.radio("",["audit","fresh"],format_func=lambda x:
            "Verified audit replay · instant" if x=="audit" else "Generate fresh day · trained model", label_visibility="collapsed")
        if source=="fresh":
            seed=st.number_input("Development seed",min_value=3000,max_value=3019,value=3001,step=1,
                help="Held-out final-test seeds 9000–9019 intentionally excluded.")
            generate=st.button("✨ Generate simulation day",use_container_width=True,type="primary")
        else:
            seed=3000;generate=False
        st.divider()
        st.caption("Simulation playback, not connected restaurant hardware. The original PotPrep v1.5 simulator and saved model checkpoints are bundled.")
    if algorithm=="Cutoff": controller="Cutoff_20_15"
    else: controller=f"{algorithm}_{supervision}"
    signature=(controller,scenario,source,int(seed))
    if st.session_state.get("signature")!=signature:
        st.session_state.signature=signature
        st.session_state.playing=False
        st.session_state.playhead=-30
        st.session_state.fresh_day=None
        st.session_state.speed=5
    if generate:
        try:
            from potprep.simulation import simulate_day
            with st.spinner("Running the original v1.5 restaurant simulation with the saved policy…"):
                st.session_state.fresh_day=simulate_day(algorithm,scenario,int(seed),supervision)
            st.session_state.playhead=-30
            st.session_state.playing=False
            st.toast("Fresh v1.5 simulation generated!")
        except Exception as exc:
            st.error(f"Fresh simulation could not run: {exc}. The verified audit replay still works.")
    if source=="fresh":
        if st.session_state.get("fresh_day") is None:
            day=None
        else: day=st.session_state.fresh_day
    else:
        day=replay_day(controller,scenario)
    return algorithm,supervision,scenario,source,int(seed),controller,day

algorithm, supervision, scenario, source, seed, controller, day = configure_sidebar()

hleft, hright = st.columns([5,2],vertical_alignment="center")
with hleft:
    st.markdown('<div class="pot-kicker">Mini-hotpot intelligence · PotPrep v1.5</div>'
                '<div class="pot-title">A warmer way to prep smarter. 🍲</div>'
                '<div class="pot-sub">Your little restaurant, powered by real simulation decisions.</div>',unsafe_allow_html=True)
with hright:
    st.markdown(chip("DEVELOPMENT SIMULATION","green")+chip("20–35 min patience","brown"),unsafe_allow_html=True)

page=st.segmented_control("Pages",["🏡 Restaurant Dashboard","📊 Model Performance","🧠 Training Insights"],
                          default="🏡 Restaurant Dashboard",key="page",selection_mode="single",label_visibility="collapsed")
if not page:page="🏡 Restaurant Dashboard"

if page.startswith("🏡"):
    st.markdown('<div class="pot-banner"><strong>🏡 Restaurant control centre</strong> · Sensor-style operational display from simulator events. '
                'Admission ends at <strong>9:00 PM</strong>, closing at <strong>10:00 PM</strong>. '
                'All displayed requests are logged separately from supervisor approvals.</div>',unsafe_allow_html=True)
    if day is None:
        st.info("Select **Generate simulation day** in the sidebar, or switch to **Verified audit replay** for instant playback.")
    else:
        @st.fragment(run_every="1s")
        def restaurant_player():
            ctl=st.columns([1,1,1,2,1.3],vertical_alignment="bottom")
            with ctl[0]:
                if st.button("⏸ Pause" if st.session_state.playing else "▶ Play",use_container_width=True,key="play_btn"):
                    st.session_state.playing=not st.session_state.playing
            with ctl[1]:
                if st.button("⟲ Reset",use_container_width=True,key="reset_btn"):
                    st.session_state.playing=False;st.session_state.playhead=-30
            with ctl[2]:
                if st.button("+15 min",use_container_width=True,key="skip_btn"):
                    st.session_state.playhead=min(720,st.session_state.playhead+15)
            with ctl[3]:
                st.select_slider("Simulation minutes per second",options=[1,5,15,30],key="speed")
            with ctl[4]:
                st.markdown(chip("🟢 Running" if st.session_state.playing else "⏸ Paused",
                                 "green" if st.session_state.playing else "brown"),unsafe_allow_html=True)
            if st.session_state.playing:
                st.session_state.playhead=min(720,int(st.session_state.playhead)+int(st.session_state.speed))
                if st.session_state.playhead>=720: st.session_state.playing=False
            st.slider("Restaurant timeline",min_value=-30,max_value=720,step=1,key="playhead",
                      format="%d min from 10:00",help="-30 is 9:30 AM opening preparation; 719 is 9:59 PM.")
            minute=int(st.session_state.playhead)
            time_label=clock_label(minute)
            frame=day["timeline"]
            match=frame.loc[frame.minute<=minute]
            if match.empty: st.warning("No simulation data for this time.");return
            now=match.iloc[-1]
            st.markdown(f'<div class="section-title">🕒 {time_label} &nbsp; '
                        +chip("Restaurant closed" if minute>=720 else ("Admissions closed" if minute>=660 else "Accepting guests"),
                              "pink" if minute>=660 else "green")
                        +chip(SCENARIO_LABELS[scenario])+"</div>",unsafe_allow_html=True)
            metrics=st.columns(5)
            values=[("Ready sets",int(now.ready_sets) if minute<720 else 0,"Prepared inventory","🥬"),
                    ("Assembling",int(now.wip_sets) if minute<720 else 0,"20-minute lead time","🍳"),
                    ("Waiting guests",int(now.waiting_customers) if minute<720 else 0,"Ingredient-set queue","⏳"),
                    ("Dining",int(now.dining_customers),"Occupied customers","🪑"),
                    ("Served today",int(now.served_total),"Completed orders","🍲")]
            for col,(name,value,note,emoji) in zip(metrics,values):
                with col:metric_card(name,value,note,emoji)
            left,right=st.columns([1.12,1],gap="large")
            with left:
                st.markdown('<div class="section-title">💗 Customer patience monitor</div>',unsafe_allow_html=True)
                show_patience(day["customers"],minute)
                st.markdown('<div class="section-title">📈 Kitchen & queue activity · last 150 minutes</div>',unsafe_allow_html=True)
                build_line_chart(frame,minute)
            with right:
                st.markdown('<div class="section-title">🧠 Latest preparation decision</div>',unsafe_allow_html=True)
                decisions=day["decisions"]
                latest=decisions.loc[decisions.decision_minute<=minute]
                if len(latest):
                    d=latest.iloc[-1]
                    raw=int(d.raw_policy_action);approved=int(d.requested_action);executed=int(d.executed_action)
                    reason=str(d.override_reason)
                    st.markdown('<div class="pot-card">'
                        +'<div class="pot-metric-label">DECISION MADE AT '+html.escape(str(d.decision_clock))+'</div>'
                        +'<div style="display:flex;justify-content:space-around;gap:10px;text-align:center;margin:16px 0">'
                        +f'<div><div class="pot-metric-label">RL REQUEST</div><div class="pot-metric-value">+{raw}</div></div>'
                        +f'<div><div class="pot-metric-label">SUPERVISOR</div><div class="pot-metric-value">+{approved}</div></div>'
                        +f'<div><div class="pot-metric-label">ACTUALLY STARTED</div><div class="pot-metric-value">+{executed}</div></div>'
                        +'</div>'+(chip("🛡️ Late-stop override","pink") if reason=="late_stop" else
                                   chip("🌋 Surge rule override","pink") if reason=="surge_support" else
                                   chip("✓ No override","green"))
                        +f'<div class="pot-metric-note">Physical maximum at that decision: {int(d.legal_action_max)} sets. '
                        'Kitchen may cap an approved request due to WIP/storage constraints.</div></div>',unsafe_allow_html=True)
                st.markdown('<div class="section-title">📜 Recent restaurant events</div>',unsafe_allow_html=True)
                recent=day["events"]
                recent=recent.loc[recent.minute<=minute].sort_values("minute",ascending=False).head(7)
                if recent.empty: st.caption("Opening preparation. First guests arrive from 10:00 AM.")
                else: st.markdown(''.join(format_event(r) for _,r in recent.iterrows()),unsafe_allow_html=True)
            b=st.columns(4)
            with b[0]:metric_card("Total started",int(now.started_sets_total),"Sets committed so far","📦")
            with b[1]:metric_card("Abandoned",int(now.abandoned_total),"Customers who left waiting","💔")
            with b[2]:metric_card("Capacity rejected",int(now.capacity_rejected_total),"Could not be admitted","🚪")
            with b[3]:
                if minute>=720:
                    metric_card("End-day food waste",int(day["summary"].get("wasted_sets",0)),
                                "Counted at restaurant closing","🍃")
                else:metric_card("Food waste", "Not final", "Measured when restaurant closes","🌙")
            st.caption("Playback records decisions from the actual PotPrep v1.5 simulator. 'Supervised' means a rule-assisted RL controller, not a newly trained policy.")
        restaurant_player()
        with st.expander("📥 Download this day's simulation logs / investigate exact values"):
            for part,title in [("timeline","Minute snapshots"),("decisions","Preparation decisions"),
                               ("events","Customer events"),("customers","Waiting-patience snapshots")]:
                st.download_button(f"Download {title} CSV",data=day[part].to_csv(index=False).encode(),
                                   file_name=f"potprep_{controller}_{scenario}_{seed}_{part}.csv",mime="text/csv",key=f"dl_{part}")
            st.json({k:(float(v) if isinstance(v,(float,np.floating)) else int(v) if isinstance(v,(int,np.integer)) else v)
                     for k,v in day["summary"].items() if k in ("admitted","served","ingredient_abandoned","started_sets","wasted_sets","waste_rate","service_rate","cumulative_reward")})

elif page.startswith("📊"):
    st.markdown('<div class="section-title">📊 Model performance lab</div>',unsafe_allow_html=True)
    st.caption("Verified operational audit · 100 development days per controller · five demand scenarios × 20 seeds. Not final held-out testing.")
    service_target=.90; waste_target=.10
    c1,c2,c3=st.columns([1,1,1.7])
    with c1:metric_card("Service threshold","≥90%","Mean fulfilment in EACH scenario","🎯")
    with c2:metric_card("Waste threshold","≤10%","Overall mean daily waste rate","🍃")
    with c3:
        st.markdown('<div class="pot-banner"><strong>Important:</strong> Pure RL and late-stop-supervised policies are separate controllers. '
                    'All values below come from development evaluation. A2C still fails surge-service requirements.</div>',unsafe_allow_html=True)
    score=audit_table("controller_scorecard.csv").copy()
    include=st.multiselect("Controllers on charts",["DQN_pure","DQN_late_stop","PPO_pure","PPO_late_stop",
                        "A2C_pure","A2C_late_stop","Cutoff_20_15"],
                        default=["DQN_pure","DQN_late_stop","PPO_pure","PPO_late_stop","A2C_late_stop","Cutoff_20_15"],
                        format_func=lambda x: CONTROLLER_LABELS[x])
    filt=score.loc[score.controller.isin(include)].copy()
    filt["label"]=filt.controller.map(CONTROLLER_LABELS)
    if len(filt):
        a,b=st.columns(2)
        with a:
            fig=px.bar(filt,x="label",y=filt.mean_daily_waste_rate*100,color="policy_type",
                       color_discrete_map={"pure_RL":"#E6A47D","rule_assisted_RL":"#91AE71","rule_baseline":"#743E2D"},
                       labels={"label":"Controller","y":"Mean waste rate (%)"},title="🍃 Food waste: lower is better")
            fig.add_hline(y=10,line_dash="dash",line_color="#C36A55",annotation_text="10% limit")
            fig.update_layout(height=370,margin=dict(l=5,r=5,t=40,b=10),paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)",showlegend=False,xaxis_tickangle=-28)
            st.plotly_chart(fig,use_container_width=True)
        with b:
            fig=px.bar(filt,x="label",y=filt.worst_scenario_fulfilment*100,color="policy_type",
                       color_discrete_map={"pure_RL":"#E6A47D","rule_assisted_RL":"#91AE71","rule_baseline":"#743E2D"},
                       labels={"label":"Controller","y":"Worst-scenario fulfilment (%)"},title="💗 Customer service: higher is better")
            fig.add_hline(y=90,line_dash="dash",line_color="#C36A55",annotation_text="90% minimum")
            fig.update_layout(height=370,margin=dict(l=5,r=5,t=40,b=10),paper_bgcolor="rgba(0,0,0,0)",
                              plot_bgcolor="rgba(0,0,0,0)",showlegend=False,xaxis_tickangle=-28)
            st.plotly_chart(fig,use_container_width=True)
        display=filt[["label","policy_type","mean_daily_waste_rate","waste_sets_per_day","fulfilment_mean",
                       "worst_scenario_fulfilment","abandoned_per_day","both_pass"]].copy()
        display.columns=["Controller","Type","Waste (%)","Waste sets/day","Fulfilment (%)","Worst scenario (%)","Abandoned/day","Pass both?"]
        for pct_col in ("Waste (%)", "Fulfilment (%)", "Worst scenario (%)"):
            display[pct_col] = (display[pct_col] * 100).round(2)
        st.dataframe(display,hide_index=True,use_container_width=True,column_config={
            "Waste (%)":st.column_config.NumberColumn("Waste (%)",format="%.2f"),
            "Fulfilment (%)":st.column_config.NumberColumn("Fulfilment (%)",format="%.2f"),
            "Worst scenario (%)":st.column_config.NumberColumn("Worst scenario (%)",format="%.2f"),
            "Waste sets/day":st.column_config.NumberColumn("Waste sets/day",format="%.2f"),
            "Abandoned/day":st.column_config.NumberColumn("Abandoned/day",format="%.2f")})
        st.caption("Downloaded raw audit CSV stores rates as fractions: 0.0924 means 9.24%.")
    st.markdown('<div class="section-title">🧁 Demand-scenario breakdown</div>',unsafe_allow_html=True)
    scenario_summary=audit_table("scenario_scorecard.csv")
    chosen=st.selectbox("Inspect controller",["PPO_late_stop","DQN_late_stop","A2C_late_stop","DQN_pure","PPO_pure","A2C_pure","Cutoff_20_15"],
                        format_func=lambda x:CONTROLLER_LABELS[x])
    sd=scenario_summary.loc[scenario_summary.controller==chosen].copy()
    sd["Waste (%)"]=(sd.mean_daily_waste_rate*100).round(2)
    sd["Fulfilment (%)"]=(sd.fulfilment_mean*100).round(2)
    st.dataframe(sd[["scenario","Waste (%)","Fulfilment (%)","waste_sets_per_day","abandoned_per_day","mean_wait_served_min"]]
                 .rename(columns={"scenario":"Scenario","waste_sets_per_day":"Wasted sets/day","abandoned_per_day":"Abandoned/day",
                                  "mean_wait_served_min":"Mean served wait (min)"}),hide_index=True,use_container_width=True)
    st.download_button("⬇ Download verified 100-day comparison",score.to_csv(index=False).encode(),
                       "potprep_development_scorecard.csv",mime="text/csv")

else:
    st.markdown('<div class="section-title">🧠 Inside the learning kitchen</div>',unsafe_allow_html=True)
    st.caption("Real training episode logs; each algorithm uses a neural network, not a tabular Q-table. This tab is for the assignment demo, not restaurant operations.")
    insight_algo=st.selectbox("Explore algorithm",["DQN","PPO","A2C"],
                              index=["DQN","PPO","A2C"].index(algorithm) if algorithm!="Cutoff" else 0)
    desc={
        "DQN":("🥕 Value-based learning","DQN estimates Q(s,a) for nine preparation actions, then chooses the highest. "
               "Its epsilon-greedy exploration decreases as training progresses."),
        "PPO":("🌸 Policy-based learning","PPO directly learns a probability distribution over preparation actions. "
               "Clipped policy updates limit how radically the policy changes."),
        "A2C":("🌱 Actor–critic learning","A2C uses an actor to select actions and a critic to estimate state value. "
               "Advantage estimates indicate whether chosen actions performed better or worse than expected.")}
    title, explanation=desc[insight_algo]
    st.markdown(f'<div class="pot-banner"><strong>{title}</strong><div style="margin-top:7px">{explanation}</div></div>',unsafe_allow_html=True)
    data=training_episodes()
    df=data.loc[data.algorithm==insight_algo].sort_values("training_episode").copy()
    smoothing=st.slider("Rolling average · training episodes",10,120,40,10)
    for src,dst in [("cumulative_reward","reward_smooth"),("waste_rate","waste_smooth"),("service_rate","service_smooth")]:
        df[dst]=df[src].rolling(smoothing,min_periods=1).mean()
    aa,bb=st.columns(2)
    with aa:
        fig=px.line(df,x="training_episode",y="reward_smooth",title="📈 Cumulative daily reward through learning",
                    labels={"training_episode":"Training episode","reward_smooth":"Rolling mean reward"})
        fig.update_traces(line_color=PALETTE[0],line_width=3)
        fig.update_layout(height=320,margin=dict(l=5,r=5,t=50,b=15),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
    with bb:
        plot=df[["training_episode","waste_smooth","service_smooth"]].copy()
        plot["waste_smooth"]*=100;plot["service_smooth"]*=100
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=plot.training_episode,y=plot.waste_smooth,name="Waste rate (%)",line=dict(color=PALETTE[0],width=3)))
        fig.add_trace(go.Scatter(x=plot.training_episode,y=plot.service_smooth,name="Fulfilment (%)",yaxis="y2",line=dict(color=PALETTE[1],width=3)))
        fig.update_layout(title="🍃 Waste vs service during training",height=320,margin=dict(l=5,r=5,t=50,b=15),
                          paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                          yaxis=dict(title="Waste (%)"),yaxis2=dict(title="Fulfilment (%)",overlaying="y",side="right"),
                          legend=dict(orientation="h",y=-.23))
        st.plotly_chart(fig,use_container_width=True)
    if insight_algo=="DQN":
        st.markdown('**🎲 Exploration decay · epsilon-greedy**')
        fig=px.line(df,x="training_timesteps",y="dqn_epsilon",labels={"training_timesteps":"Training steps","dqn_epsilon":"Epsilon"})
        fig.update_traces(line_color=PALETTE[2],line_width=3)
        fig.update_layout(height=235,margin=dict(l=5,r=5,t=15,b=3),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('**🔎 Logged DQN Q-values at a late restaurant state**')
        q=dqn_q_audit()
        qs=q.loc[(q.scenario==scenario)&(q.seed==3000)].sort_values("minute")
        if qs.empty:qs=q.iloc[:1]
        chosen_minute=st.select_slider("Audited decision time",options=qs.minute.astype(int).tolist(),
                                        format_func=clock_label)
        record=qs.loc[qs.minute==chosen_minute].iloc[0]
        qvals=[float(record[f"q_{i}"]) for i in range(9)]
        fig=px.bar(x=list(range(9)),y=qvals,labels={"x":"Request action (sets)","y":"Predicted Q(s,a)"})
        fig.update_traces(marker_color=[PALETTE[1] if j==0 else PALETTE[0] for j in range(9)])
        fig.update_layout(height=270,margin=dict(l=5,r=5,t=8,b=10),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
        st.caption(f"Historical Q-audit state: ready={int(record.ready)}, waiting={int(record.waiting)}, "
                   f"DQN preferred action={int(record.selected_action)}, legal maximum={int(record.legal_max)}. "
                   "Q-values are model predictions, not guaranteed true returns.")
    else:
        st.markdown('**🎯 Learned action requests by time of day**')
        ledger=audit_table("decision_ledger.csv")
        subset=ledger.loc[(ledger.algorithm==insight_algo)&(ledger.mode=="pure")]
        subset=subset.copy();subset["hour"]=((600+subset.decision_minute)//60).astype(int)
        grouped=subset.groupby("hour",as_index=False)["raw_policy_action"].mean()
        fig=px.bar(grouped,x="hour",y="raw_policy_action",labels={"hour":"Hour of day (24h)","raw_policy_action":"Mean raw request (sets)"})
        fig.update_traces(marker_color=PALETTE[0])
        fig.update_layout(height=280,margin=dict(l=5,r=5,t=5,b=12),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)
        st.caption("Actual raw decisions from the trained pure policy across 100 development days, not theoretical policy probabilities.")
    st.markdown('<div class="section-title">🧪 Inspect the saved neural network at a chosen decision</div>',unsafe_allow_html=True)
    inspect_step=st.slider("Decision index (0 is opening prep at 9:30 AM)",0,48,45,1)
    if st.button("🔍 Inspect trained policy at this state",key="inspect_model"):
        try:
            from potprep.simulation import inspect_action_values
            with st.spinner("Reading the saved network weights (no training performed)…"):
                label,values,at=inspect_action_values(insight_algo,scenario,3000,inspect_step,
                                                       "late_stop" if supervision=="late_stop" else "pure")
            fig=px.bar(x=list(range(9)),y=values,labels={"x":"Prepare action (sets)","y":label})
            fig.update_traces(marker_color=PALETTE[1])
            st.plotly_chart(fig,use_container_width=True)
            st.caption(f"Trained network inference at {clock_label(at)} on scenario {scenario}, development seed 3000. "
                       "This is a policy snapshot, not a replayed training gradient update.")
        except Exception as exc:
            st.error(f"Network inspection unavailable: {exc}")
    with st.expander("⚙️ Reward design, updates & experiment limitations"):
        st.code("reward = +6 × served − 4 × started − 0.05 × customer_wait_minutes − 12 × abandoned − 12 × unfulfilled_at_close")
        st.markdown("**Reward coefficients are fixed** across episodes. DQN changes Q-network weights; PPO changes policy/value-network weights; A2C changes actor/critic weights. "
                    "The training episode CSV does **not** contain per-gradient weight differences, PPO KL or critic losses. We do not fabricate them.")
        st.markdown("**Development only:** the results displayed were used for iterative experimentation. Held-out final-test seeds 9000–9019 have not been evaluated in this dashboard.")
    st.download_button("⬇ Download original training episodes",df.to_csv(index=False).encode(),
                       f"potprep_{insight_algo.lower()}_training_episodes.csv",mime="text/csv")

st.markdown('<div class="pot-footer">🍲 PotPrep · PREP SMARTER. WASTE LESS. · Simulation and research prototype · Not connected to real sensors or customers.</div>',unsafe_allow_html=True)
