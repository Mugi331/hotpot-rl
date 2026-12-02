# Mini-hotpot RL simulator: Version 1 design contract

**Status:** Proposed baseline configuration, to be calibrated against simple baseline policies.
**Research aim:** Minimise wasted *committed* ingredient sets, conditional on acceptable service outcomes. DQN, PPO and A2C must share exactly this simulator.

## What the agent does and does not control

The agent chooses an INTEGER number of standardised individual mini-hotpot sets to START assembling, every 15 simulated minutes. There is one set per customer, without menu variety. Raw materials are assumed sufficient for the whole day, and **no raw inventory or raw stockout** is represented. The agent does NOT control arrivals, seating, dining time, patience, food purchasing, soup, cooking, external queues, weather or future demand.

## Operating day and customer flow

- 10:00–22:00 (720 simulated minutes); independent 48-step daily episodes (one action per 15 minutes). A separate internal one-minute clock processes events.
- Last customer admission before 21:00; customer occupancy beyond 22:00 is not simulated. Customers already served by 22:00 count as fulfilled even if their dining would continue past closing; unserved waiting orders at closing count as unfulfilled. The dining beyond closing simplification must be disclosed.
- 50 maximum **simultaneous** admitted customers. Customers over this limit are immediately capacity-rejected (no external queue); total arrivals in a day may exceed 50. Rejections are excluded from the primary preparation reward but are recorded in evaluation because they can be affected indirectly by delays.
- Admitted customers occupy a seat while waiting for a set and while dining. Dining duration 40–60 minutes. Customers are served directly if ready stock exists; otherwise they wait FIFO.
- Patience sampled 20–35 minutes. Satisfaction remains 100 until a 5-minute grace period, then declines linearly to 0 when the customer's individual patience is reached. At that limit the customer abandons. Satisfaction is a DISPLAY METRIC derived from waiting; its loss is NOT separately penalised on top of waiting and abandonment.
- No raw material stockout is possible. However, **no ready sets** on admission still causes a ready-stock shortage event. An admitted customer can wait and eventually abandon if the agent fails to prepare enough. Customers still unserved at closing are a distinct service-failure category.

## Preparation and inventory accounting

- All raw supply is abstracted away. Preparation lead time is 20 minutes, with a maximum of 12 sets simultaneously being assembled.
- Action space `Discrete(9)`: desired starts = 0,1,...,8 sets at each decision.
- Storage capacity reserves 30 positions across ready sets AND committed WIP, so finishing WIP never overflows storage. WIP uses both a prep position and a reserved future ready-stock position.
- Prepared ready stock at opening: 4 fixed sets, identical for all policies. This represents pre-opening work; counts toward end-of-day waste if unsold.
- Actions not feasible under prep slots/storage/time are *safely capped*: `executed=min(requested,8,12-WIP,30-ready-WIP)`. If not enough time remains for preparation to finish strictly before 22:00, executed action is 0. The simulator records any capping as a metric.
- WIP and ready stock remaining at closing count as discarded prepared-set waste; unused raw ingredients do not count. End-of-day identity: `opening_ready + started = served + discarded`. Waste from prep committed at closing is included; no spoilage during the day is modelled.

## Demand generator

- Arrival events are pre-generated from illustrative hourly Poisson rates. Five scenarios: weekday, weekend, public holiday, unexpected lunchtime surge, unexpected evening drop. All parameter values are hypothetical, NOT fitted to real transactions.
- Time and known day-type flags are included in the observation. Surprise surge/drop is NEVER disclosed as an observation; the agent must infer demand shifts from actual recent arrivals.
- Identical scenario+seed produces the same exogenous potential arrival events, patience and dining time under every policy. Policies can still admit different customers due to occupancy, but the potential arrivals themselves are held constant.
- Weather and separate festival flags are intentionally excluded from v1. Add them only if a defensible demand mechanism uses them; otherwise they are redundant or uninformative.

## Observation (13 bounded values, float32)

`[time_fraction, sin_time, cos_time, ready_fraction, WIP_fraction, WIP_due_within_15min_fraction, waiting_fraction, oldest_wait_fraction, occupancy_fraction, arrivals_last_15min_fraction, arrivals_last_60min_fraction, weekend_flag, public_holiday_flag]`.

The agent sees only current and past information. It does not see future realised arrivals, the hidden demand shock or future customer patience.

## Reward (fixed coefficients across training and testing)

At each decision interval:

```
reward = +2.0*(newly_served)
         -0.05*(new_waiting_customer_minutes)
         -12.0*(new_ingredient_abandonments)
         -12.0*(new_unfulfilled_at_closing)
         -3.0*(prepared_sets_discarded_at_closing)
```

The abandonment penalty is *in addition* to the minutes waited, intentionally distinguishing frustration/delay and outright service failure. Satisfaction score is only a reporting metric, so it adds no duplicate penalty. Reward coefficients are initial design choices, not universal constants; validate with baselines, ablation and reward-weight sensitivity. No separate capacity-rejection penalty in v1, but report the number prominently.

To preserve the **primary food-waste objective**, report performance with a service-floor condition (e.g. at least 90% admitted-customer fulfilment and acceptable waiting/abandonment), then compare waste among feasible policies. Do not declare the winner from cumulative reward alone. The floor is provisional, to be reviewed after baseline simulations.

## Termination vs truncation

- Natural day ends after action 48 and the closing flush: `terminated=True, truncated=False`. `48` is the natural horizon, *not* a truncation cap.
- An external debug/experimental interruption before natural closing is a `truncated=True` event in a special wrapper, not implemented in the main environment. Never silently cut normal days short.
- No future days are linked: inventory, guests and clock reset at the next `reset()`; learned network weights persist across training episodes.

## Learning and evaluation

- Core algorithms: SB3 DQN, PPO, A2C. All use a common environment and safe action capping. This is NOT true action masking: although `env.action_masks()` exposes legal actions for a future MaskablePPO extension, standard SB3 DQN/A2C/PPO do not apply this mask automatically.
- DQN: epsilon-greedy linear decay from 1.0 to 0.05 over the first 50% of training; experience replay; default study initial learning rate 1e-4.
- PPO: on-policy rollouts 256 transitions, learning rate 3e-4 initially. A2C: on-policy rollout 48 transitions, learning rate 7e-4 initially. All use gamma=0.995.
- These are starting hypotheses. Compare 1e-4/3e-4/1e-3 learning-rate candidates where appropriate and tune shortlisted model(s) on validation seeds, never on held-out seeds.
- GLIE is not claimed: deep DQN with a finite epsilon floor does not have greedy-in-the-limit behaviour, and PPO/A2C are not epsilon-greedy.
- Comparison baselines: fixed schedule, inventory threshold and recent-demand-aware rule, all subject to the same preparation cap.
- Validation checkpoint selected using held-out-from-training **validation** episodes. Afterwards evaluate all candidates on exactly the same **test** scenarios/seeds. Report mean +/- SD, scenario-specific waste, service rate, abandonment, waits and capacity rejections, not just model reward.
- A pretrained agent's Streamlit demonstration uses `predict(..., deterministic=True)` and NEVER trains live; fixed reward coefficients, no per-episode reward-function fitting.

## Prototype tabs and logs

1. **Day playback**: Scenario/model selector, step through 10–22 timeline, occupancy, ready/WIP stock, demand, actions, wait, rejected/served, end waste and cumulative reward. Model inference based on saved checkpoint, not live Colab training.
2. **Model comparison**: same-seed metrics DQN, PPO, A2C and three baselines; by-demand comparisons, mean/SD, service vs waste Pareto plot; show capacity-related rejections separately.
3. **Training insights**: episode reward moving average, value/policy losses from TensorBoard where available. DQN epsilon/TD loss and optional Q(s,a) vector, **not a Q-table**; PPO policy/value loss, entropy, approx KL, clip fraction; A2C policy/value loss and entropy. Parameter-change-by-parameter plots are unnecessary and misleading.

## Dataset and metric definitions

- Total arrivals = admitted + capacity-rejected.
- Admitted = served + ingredient-abandoned + unfulfilled-at-closing.
- Ingredient fulfilment rate = served / admitted (use 0 or clearly labelled NA if no admissions). Also report overall arrival coverage = served / all arrivals to detect misleading gains from restricting admissions. Total lost sales = capacity-rejected + ingredient-abandoned + unfulfilled-at-closing.
- Ready-shortage event = admitted arrival encountering no ready set, regardless of whether served later. Do not confuse this with a lost sale.
- Prepared-set waste = closing ready sets + closing WIP; waste rate = waste / (opening-ready + started sets).
- Waiting-customer minutes include all admitted customers' time in the ingredient queue, including those who eventually abandon. Average/p95 *served* waiting time is separately defined.
- Satisfaction score = 100 for wait <= 5 min, decreases linearly for each customer's own patience 20–35 min; 0 for abandonment/closing failure.

## Checks required before training

- 48 steps per episode, with normal `terminated=True` only at closing.
- Identical potential-arrival tapes for same (scenario, seed).
- All observations bounded [0,1] and no future arrivals leaked.
- Simultaneous occupancy <=50; concurrent WIP <=12; ready+WIP <=30.
- Customer and inventory mass balance identities at closing.
- All agents use the same config and held-out evaluation seeds.
- Action capping, zero-preparation pathological policy, and baseline metrics sanity-checked.

## Required changes to report sections 1–2 (do not forget!)

- **1.3 Objective 1**: Replace “raw and prepared inventory” with “prepared-set inventory, preparation work in progress, and operational capacity constraints”.
- **1.4 Scope**: Delete statements about initial raw ingredient quantities and no raw replenishment; instead explicitly assume sufficient raw ingredients for all episodes and no raw-stockout modelling. No raw category bookkeeping is needed.
- **1.4 Limitations**: Explain that raw-ingredient availability and procurement are abstracted away and therefore raw stockouts are not considered; do not refer to finite ingredient inventories.
- **2.2–2.4**: Reword “conversion of available raw ingredients” as “advance assembly of standardised ingredient sets” wherever it implies raw-stock quantities are state variables.
- **1.5**: Keep *ready-stock shortages* because they remain central despite unlimited raw supplies. Specify unserved completed or committed unfinished sets for waste.
- **1.5**: A common evaluation reward applies to ALL strategies (DRL and baselines).

## Future refinements, not v1 dependencies

- Weather, more festival categories, variable preparation time, realistic opening-stock planning, more complex satisfaction models, true masking for all three algorithms (requires nontrivial algorithm-specific implementation), multi-day inventory, and actual transaction-data calibration.
