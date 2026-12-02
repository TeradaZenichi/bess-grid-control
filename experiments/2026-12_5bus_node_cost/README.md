# 5-bus case, economic `node_cost` (December 2026)

Frozen record of the first complete experiment: SAC and MPC for the BESS `b1` at
`bus_004_lv` of `data/switzerland/5bus`, minimizing the node energy cost. Code tag:
`exp-5bus-node-cost-v1`.

## Setup

- Case: 5-bus Swiss feeder, BESS 100 kWh / 40 kW / 50 kVA, 24 ASAP EVSEs, PV at
  `bus_005` (not at the BESS node). The node always imports.
- Tariff: `standard_prices_2023_tariff.csv`, the 2023 rule (0.1905/kWh on weekdays
  07:00-20:00, 0.1505 otherwise, sell at 20%) extended to 2024.
- Data split: training = 2023 without days 15-21 of each month; validation = those
  12 weeks (checkpoint selection); test = 2024 in weekly windows, used once.
- Metric: node energy cost plus the terminal SoC settlement (missing energy bought,
  surplus sold at the closing prices), each window starting at SoC 0.5.
- Simulator: Torch environment for everything. The MPC is replayed on the idle node
  load series, which is exact because the node import is the idle load plus the BESS
  power.

## Controllers

- SAC (`configs/sac_config.json`, `configs/sac_mlp_config.json`): one-dimensional
  `p_soc` action, reward relative to the idle battery, potential-based shaping with
  stored energy at the mean 2023 buy price, 24 h tariff ahead in the observation, random
  initial SoC, window ends bootstrapped. gamma 0.999, nsteps 1, replay 100k,
  critic_lr 2e-4, 40 episodes, MLP 64x64 over 8 steps of history.
- MPC (`configs/mpc_config.json`): 24 h receding-horizon LP (HiGHS), node load forecast
  as the mean of the last 6 same-type days (weekday or weekend), terminal value 0.17 per
  stored kWh. Forecast and terminal value chosen on the training windows
  (`mpc_selection/summary.txt`).

## Results

| Stage | Result |
|---|---|
| Optuna `sac_v1` (39 trials, `optuna_sac_v1/trials.csv`) | best 97.3% of the optimum on validation; gamma >= 0.998 and nsteps 1 decisive |
| SAC seeds on validation (`seeds_confirm_v1/`) | 96.6, 96.0, 96.3% of the optimum (DP, 11,702.51; idle 11,824.31) |
| MPC on validation | 99.96% of the optimum |

Test year 2024, continuous operation (`test_2024_continuous/summary.csv`, one window,
one terminal settlement; share of the perfect-forecast MPC gain):

| Controller | Adjusted cost | Gain over idle | Share |
|---|---|---|---|
| Idle | 44,734.88 | 0 | 0% |
| MPC | 44,211.32 | 523.56 | 99.7% |
| MPC, perfect forecast | 44,209.55 | 525.33 | 100% |
| SAC seed 42 | 44,210.05 | 524.83 | 99.9% |
| SAC seed 43 | 44,211.20 | 523.67 | 99.7% |
| SAC seed 44 | 44,215.17 | 519.71 | 98.9% |

`test_2024_weekly/` keeps the first test with 53 weekly windows (SAC 99.6, 97.3 and
80.8%). Those windows start on Monday and end on Sunday night, where the settlement
credits leftover energy at the sell price; seed 44 charges on weekends for Monday and
lost 94 of its 99 gap there (`test_2024_weekly/soc_daily.png`). The MPC total is the
same in both tests because it always ends the week below the initial SoC, where the
settlement buys at the price it would pay anyway.

## Conclusions

- The training formulation works: SAC learns the arbitrage without a model or forecast
  and matches the MPC on the unseen year (99.5% mean over three seeds, 98.9 to 99.9%).
- Robust to the seed: 96.0 to 96.6% on validation and 98.9 to 99.9% on the continuous
  test; the three seeds learn the same daily cycle. Three seeds and an easy case:
  confirm with 5+ seeds on the PV case before generalizing.
- Short evaluation windows can distort the result: their terminal settlement
  penalizes policies that keep energy for the next window. Report continuous
  operation.
- This case is easy for the MPC (the optimum is close to a fixed time rule and the
  forecast barely matters). It validates the method, not the advantage of learning.

## Reproduce

| Stage | Code | Command |
|---|---|---|
| Optuna `sac_v1` | commit `eedae24` (gamma 0.99, replay 10k, 104 episodes as defaults) | `python train.py` (3 terminals) |
| SAC seeds `confirm_v1` | commit `cfa8db3` | `python -m tests.run_seeds` |
| MPC selection | tag `exp-5bus-node-cost-v1` | `python -m tests.mpc_forecast` |
| Test 2024 | tag `exp-5bus-node-cost-v1` | `python test.py` |

`archives/` holds the raw results (checkpoints, logs, Optuna database); extract from the
repository root with `tar -xzf experiments/2026-12_5bus_node_cost/archives/<file>.tgz`.
