# Local BESS controllers

Controllers for one BESS: an MPC baseline and SAC specialists, one class per objective in
both. Run commands from the repository root. Results of finished experiments are in
[experiments/](../experiments/).

## Organization

```text
controllers/
    base.py             # BaseController, Config, case_folder, node_scope
    config.json         # shared settings (controller_type, case_path, reward_term, degradation, objectives, ...)
    objectives.py       # Objectives: terms, weights and limits of each objective (Torch scopes, MPC limits)
    episodes.py         # training blocks and validation weeks of the case
    normalization.py    # fixed observation scales
    mpc/
        node_cost.py    # plan() (LP, HiGHS), PowerLimits and NodeCostMPC (EconomicMPC on named observations)
        forecast.py     # node load forecasts (similar_days, ...)
        replay.py       # idle_run, node load caches, MPC replayed on the idle node load
        grid.py         # grid MPC: per-phase LP with linearized voltage, VUF and loading
        config.json     # horizon, forecast, history, terminal_price, grid (sensitivities)
    rules.py            # local rules: volt-var/volt-watt, phase balance, peak shaving
    sac/
        train.py        # SACTrainer: generic SAC with the objective hooks
        node_cost.py    # NodeCostSAC: node cost specialist
        torch_collection.py, torch_replay.py   # batched Torch collection and replay
        observation.py, actions.py, networks.py   # feature names, action maps, actor and critics
        architectures/{mlp,gru}/               # encoders and their settings
        config.json     # SAC settings (gamma, lrs, replay, episodes, action_mode)
```

Specialists are chosen by `reward_term` (`node_cost` -> `NodeCostSAC` and the
`NodeCostMPC` planner). A new objective adds one class per algorithm with the same name.

## Configuration

Edit the JSON files; there are no argument parsers. `Config.controller(kind, settings)`
merges `controllers/config.json`, the controller's own `config.json` and per-run
overrides. `controller_type` (`mpc` or `sac`) only names the results folder.

- `case_path`: case `config.json` (`data/switzerland/5bus` first experiment,
  `data/switzerland/5bus_v3` paper case, `5bus_v2` its unity power factor version).
- `bess_id`, `bus`, `extra_features`: controlled device and local observation scope.
- `reward_term`: objective (`node_cost`).
- `degradation`: battery wear cost, in every objective (below).
- `evaluation`: OpenDSS annual cross-check (`tools/evaluate_controller.py`); `replay` names a
  `tools.compare_grid` controller whose Torch commands are replayed.

Results: `results/<case>/<objective>/<agent>/<run>/<architecture>/seed_<n>`
(`Config.output_path`); Optuna studies in `results/<case>/<objective>/sac/optuna/`,
comparisons in `results/<case>/<objective>/comparisons/`, caches in `results/<case>/cache/<version>/` (`controllers.base.CACHE_VERSION`, now `v2`: causal forecasts; older caches are kept).

## Objective and degradation cost

The objective of every controller is the node energy cost plus the battery wear:

    cost per step = node bill + cycle_cost/2 * cell throughput + calendar_cost * E * dt * max(SoC - calendar_soc, 0)

- Node bill: import at the buy price, export at the sell price, at the BESS transformer
  meter: the busbar and the feeder nodes behind it settled as one meter
  (`controllers.base.node_scope`; Torch `node_cost` with `meter` and `terminal`, LV side of T4, cable losses included).
- Cycle wear: `cycle_cost` per kWh discharged from the cells (0.025), charged as half
  of it per kWh of cell throughput (charge + discharge).
- Calendar wear: `calendar_cost` per kWh of capacity and hour, per unit of SoC above
  `calendar_soc` (0.00089 above 0.5).

Both wear terms are linear: the MPC LP and its replay stay exact. In the Torch
environment they are the reward terms `throughput` and `soc_reserve`
(`controllers.objectives.Objectives.wear`). Sources and calibration in
[5bus_v3/SOURCES.md](../data/switzerland/5bus_v3/SOURCES.md).

## MPC

`plan()` solves a 24 h LP with HiGHS: charge, discharge, import, export, stored energy
and energy above the calendar SoC, with the node balance and the energy balance with
efficiencies. The energy left at the horizon end is valued at `terminal_price`. The node
load comes from a forecast of the measured history (`similar_days`: mean of the last
N days of the same day type). `NodeCostMPC` applies the first step in OpenDSS;
`replay.run` approximates the bill for offline tuning using an idle T4 trace.
Closed-loop comparisons settle the actual net import on the LV side of T4, including cable losses.
Before acting, `MeterForecast` subtracts the previous executed battery power from the reading.
After each interval it stores the measured import minus the executed AC power in that lane.
The history starts empty at every reset. The current-step regression uses only training rows
whose entire lag set belongs to the same training window. The perfect MPC alone receives future loads.
`python -m tests.mpc_forecast` selects the forecast and `terminal_price` on the
training windows.

## Grid baselines

Baselines for the grid objectives (voltage, unbalance, transformer loading), per phase:
local rules (`controllers/rules.py`: volt-var/volt-watt, phase balancing, peak shaving)
and a grid MPC (`controllers/mpc/grid.py`: the node-cost LP with per-phase p and q and a
power flow linearized with constant sensitivities). `python -m tools.compare_grid [names]`
evaluates them closed loop in the Torch environment. Phase transfers go through the DC link
of the inverter in both environments (the cells see only the net power). Formulations,
metrics and results: [grid-baselines.md](grid-baselines.md).

## SAC

- Observation (80 features per step, MLP history of 8 steps): local phase voltages and
  angles, meter P/Q and loading, VUF, SoC, previous executed P/Q, current prices,
  calendar, published buy prices and hourly means of the common 24 h demand forecast.
  The residual also receives the MPC dispatch. Scales in `normalization.py` and the
  case `observation_scaling` block.
- Action `p_soc`: one value, total active power limited by the energy available in the
  interval, split evenly over the phases, Q = 0.
- Hooks of `SACTrainer`, overridden by each specialist: `scopes()` (reward terms),
  `initial_soc()`, `reward()` (training reward) and `settlement()` (terminal SoC at the
  end of a validation window).
- `NodeCostSAC` uses random initial SoC, metered cost, wear and potential shaping.
  Validation and test include terminal settlement. Subtracting battery power from the
  meter still leaves action-dependent losses, so training no longer adds back an idle bill.
- Defaults: gamma 0.999, one-step targets, replay 100k, critic lr 2e-4, 40 episodes, 64 lanes.
- Split (`training_split`): 2023 for training, days 15-21 of each month for
  validation; 2024 is the test year.

`python train.py` trains once (`OPTUNA = False`) or runs the Optuna study `STUDY`
(SQLite, several terminals in parallel). `python -m tests.run_seeds` trains seeds of one
configuration.

## Evaluation

- `python -m tools.compare_grid [names]` with `WINDOWS = "test"`: test year in the Torch environment,
  continuous operation (one window), for any controller (idle, MPC, MPC with perfect forecast, rules,
  grid MPC, `sac/<objective>/<run>`, `residual_sac/<run>`; all seeds). Cost includes wear and the
  terminal SoC settlement. Short windows add one settlement each and distort results.
- `python -m tools.evaluate_controller`: OpenDSS annual cross-check. Without `evaluation.replay` it runs
  the economic MPC in closed loop (`NodeCostMPC`, the same forecasts as `EconomicMPC`). With
  `evaluation.replay` set to a `tools.compare_grid` name, it records that controller's per-phase commands
  in Torch and applies them open loop in OpenDSS (learned policies are checked this way). Reports the
  T4 bill and the voltage, VUF and T4 overload excesses at the BESS node, per step and per year, from the raw
  OpenDSS measurements with the numpy penalties of `controllers.objectives` (the definitions of the Torch terms;
  on one day of 2023 the two simulators agree within 1e-4 relative), plus network-wide voltages, VUF and
  loading. The [J1 validation protocol](papers/j1-validacao.md)
  specifies the matched T4 metrics and the scope of the open-loop comparison.

## Interface

```python
from controllers.mpc.node_cost import NodeCostMPC

controller = NodeCostMPC(bess_parameters, settings, scaling=scaling)
controller.reset()
command = controller.act(local_observation, objective)
```

Input: the pre-action `env.observe_controller()` data of the BESS node. Output: one
`TotalAction` or `PhaseAction` in pu of the network base; P > 0 charges, Q > 0 injects.
Device limits are applied by the environment; they do not guarantee network safety.
