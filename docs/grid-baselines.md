# Grid baselines

Baselines for the grid objectives of paper 1 (voltage, unbalance, transformer loading)
at the BESS node of `5bus_v2`: local rules from standards and the literature, and a grid
MPC with a linearized power flow. Code: `controllers/rules.py`, `controllers/mpc/grid.py`,
`tools/compare_grid.py`. Controller overview in [controllers.md](controllers.md).

## Setting and notation

- BESS `b1` on the busbar `bus_004_lv`: 100 kWh, 40 kW charge and discharge, 50 kVA
  (16.7 kVA per phase), efficiencies 0.95 / 0.95, SoC 0.1-1.0.
- Node $\mathcal{N}$: the busbar and the four feeder nodes behind transformer T4
  (`controllers.base.node_scope`), 5 three-phase buses, 15 phase nodes.
- Command per phase $j \in \{a, b, c\}$: $p_j$ (kW, + charge) and $q_j$ (kvar, + injected),
  as in the environment. $P = \sum_j p_j$ is the net power. Step $\Delta t = 0.25$ h.
- Idle signals: the same quantities with the BESS idle, from one cached run of the Torch
  environment: node load $L$ (kW, at the T4 meter), phase voltage magnitudes $V^0_i$,
  negative-sequence voltage $z^0_b$ and T4 LV phase currents $I^0_j$.

### BESS model: phase transfers through the DC link

The cells see only the net power. With $C = \sum_j \max(p_j, 0)$ and
$D = \sum_j \max(-p_j, 0)$ (so $P = C - D$), the energy changes by

$$\Delta E = \Big(\eta_c \max(P, 0) - \frac{\max(-P, 0)}{\eta_d} - \ell\Big)\Delta t,
\qquad \ell = \ell_Q + 2(1 - \eta_{inv}) \min(C, D)$$

where $\min(C, D)$ is the power moved between phases, which passes two inverter
conversions (AC → DC → AC) with $\eta_{inv} = 0.975$ each, and
$\ell_Q = \frac{0.5}{3}\sum_j (q_j / 16.7)^2$ is the reactive loss of the case. Cycle wear
applies to the net cell throughput plus $\ell$. With equal phases nothing changes from the
earlier model, which charged and discharged the cells for the moved power (efficiencies
and cycle wear on it): the balancing rule without SoC holding cost about 510 CHF more than
the idle battery over the validation weeks, against 139 now with SoC holding. Same model in the Torch and OpenDSS environments.

Losses are paid from the energy above the minimum SoC plus the net charge after efficiency. When
they exceed it, the transfer shrinks by the ratio available/losses and Q by its square root (the
Q loss is quadratic), while the net power is kept; the energy limits then apply to the net part
only. Before this fix (2026-12-15) all active powers shrank together, which also cut the net charge
that pays the losses: at the minimum SoC, b1 with [10.2, -10, 0] kW executed [3.876, -3.8, 0] kW
with 0.19 kW of losses and a constant SoC (0.029 kWh unaccounted per step); now [4.0, -3.8, 0] kW and
an exact balance (tests below 1e-8 kWh per step, both models agree on random commands).

## Metrics

Closed loop in the Torch environment (exact three-phase power flow), validation weeks of
2023 (days 15-21 of each month, 12 windows, 8,064 steps), SoC 0.5 at each start:

| Metric | Definition |
|---|---|
| Cost | Net T4 LV meter bill including feeder losses + cycle and calendar wear + terminal SoC settlement |
| Voltage excess | $\sum_t \sum_{i \in \mathcal{N}} [\max(0.95 - V_i, 0) + \max(V_i - 1.05, 0)]\,\Delta t$ (pu·h) and the share of steps with any node outside |
| VUF excess | $\sum_t \sum_b \max(\mathrm{VUF}_b - 2, 0)\,\Delta t$ (%·h), $\mathrm{VUF}_b = 100\,\lvert V^-_b\rvert / \lvert V^+_b\rvert$, and the share of steps above 2 % |
| Overload | $\sum_t \max(\max_j \lvert I_j\rvert / I_{rated} - 1, 0)\,\Delta t$ at the T4 LV terminal, hours above rating, peak loading |
| Phase spread | share of steps and peak of $\max_j S_j - \min_j S_j$, $S_j = \sqrt{p_j^2 + q_j^2}$, above 4.6 kVA |
| Dispatch | net power of the base controller (the economic MPC of a residual SAC, else the request), requested and executed: construction error $\lvert P^{req} - P^{base}\rvert$ and environment deviation $\lvert P^{exe} - P^{req}\rvert$ (mean and max kW, kWh), mean per-phase deviation, share of steps with a phase limited (P or Q off the request by more than `SATURATION_KW` = 1e-6), energy moved between phases and its losses, Q losses (kWh) |

The 4.6 kVA phase spread is the VDE-AR-N 4105 limit for German LV installations. It is
reported, not enforced: it is a local rule written for installations that cause
unbalance, while a balancing BESS compensates the houses, and a DSO-owned BESS may be
exempt.

## Local rules

Each rule uses only measurements before the action, at the BESS bus and the T4 meter; the
environment clips commands to the ratings and the SoC limits.

**Volt-var and volt-watt** (`volt_var_watt`). Each phase follows its own busbar voltage
$v_j$ with piecewise-linear curves:

$$q_j = 16.7\, f_Q(v_j), \qquad f_Q: (0.92, 0.98, 1.02, 1.08) \mapsto (0.44, 0, 0, -0.44)$$
$$p_j = \tfrac{40}{3}\, f_P(v_j), \qquad f_P: (0.94, 0.98, 1.02, 1.06) \mapsto (-1, 0, 0, 1)$$

with reactive power priority ($\lvert p_j\rvert \le \sqrt{16.7^2 - q_j^2}$). The Q curve is the
IEEE 1547-2018 category B default; the P droop for storage follows Zeraati et al. (2016).

**Phase balancing** (`phase_balance`, Weckx and Driesen 2015). With the idle import per
phase $(L^P_j, L^Q_j)$ measured at the meter (previous BESS power removed):

$$p_j = s\,(\bar L^P - L^P_j) + \frac{h}{3}, \qquad q_j = s\,(L^Q_j - \bar L^Q),
\qquad h = \mathrm{clip}\Big(\frac{(0.5 - \mathrm{SoC})\, E}{1\ \mathrm{h}}, -40, 40\Big)$$

so the three meter phases become equal; $s \le 1$ scales the zero-sum part into the phase
rating, and $h$ holds the SoC at 0.5 (without it the inverter losses empty the battery and
balancing stops).

**Peak shaving** (`peak_shaving`, Oudalov et al. 2007). With the idle node import $L$ and
the meter rating $S_{rated}$ (T4, 125 kVA):

$$P = \begin{cases} 0.8\,S_{rated} - L & L > 0.8\,S_{rated} \ \text{(discharge)} \\
\max(0.5\,S_{rated} - L, 0) & \text{otherwise (recharge)} \end{cases}$$

clipped to ±40 kW and split equally over the phases.

## Economic MPC

The node-cost LP of [controllers.md](controllers.md#mpc) (24 h horizon, `similar_days`
forecast of the node load, terminal price 0.17, linear wear), with $P$ split equally over
the phases. It is the baseline of the economic objective and shows what each grid
objective costs.

## Grid MPC

Receding horizon of 24 h ($n = 96$ steps), first step applied. Variables per step $k$:
$p^\pm_{jk}, q^\pm_{jk} \ge 0$ ($p_{jk} = p^+_{jk} - p^-_{jk}$), net charge and discharge
$c_k, d_k$, import and export $m_k, x_k$, stored energy $E_k$, energy above the
calendar SoC $e_k$, and the slack variables of the grid terms. Objective:

$$\min \sum_k \Big[\pi^b_k m_k - \pi^s_k x_k + \tfrac{\kappa}{2}(\eta_c c_k + d_k/\eta_d)
+ \gamma\, e_k + \lambda_V \sum_i (u_{ik} + o_{ik}) + \lambda_U \sum_b w_{bk}
+ \lambda_I \sum_j r_{jk}\Big]\Delta t - \pi_T E_n + \text{tie-breaks}$$

subject to, for every step:

- $\sum_j p_{jk} = c_k - d_k$ and $m_k - x_k = L_k + c_k - d_k$ (node balance);
- $E_k = E_{k-1} + \big[\eta_c c_k - d_k/\eta_d - (1 - \eta_{inv})(\sum_j (p^+_{jk} + p^-_{jk}) - c_k - d_k)
  - \frac{0.5}{3} \sum_j \frac{q^+_{jk} + q^-_{jk}}{16.7}\big]\Delta t$: the transfer term is
  $2(1 - \eta_{inv}) \min(C, D)$ of the environment when $c_k d_k = 0$, which holds at the
  optimum because charging and discharging at once loses energy; the last term is the
  chord of the quadratic reactive loss $\ell_Q$ (exact at 0 and at the rating, above it in
  between), so the plan keeps enough energy to pay it. Without it the MPC planned Q it
  could not pay at the minimum SoC: the environment cut the command and the unbalance MPC
  left 19.6 %·h of VUF excess in the December week (0.02 %·h with it);
- $E_k - e_k \le 0.5\,E$ (calendar wear), SoC and power bounds, and an inner octagon for
  the phase rating: $p_{jk}\cos\theta + q_{jk}\sin\theta \le 16.7$, $\theta = 0, 45°, \dots$;
- voltage: $V^0_{ik} + g_i^\top u_k - o_{ik} \le 1.05$ and $V^0_{ik} + g_i^\top u_k + u_{ik} \ge 0.95$;
- unbalance: $\Re\big[(z^0_{bk} + G_b u_k) e^{-\mathrm{i}\theta}\big] \le \rho_{bk}$ for the 8 angles, and
  $\rho_{bk}/\cos(\pi/8) - w_{bk} \le 2$ (the octagon underestimates $\lvert z\rvert$ by at
  most $\cos(\pi/8)$, so the division makes the limit conservative);
- overload: the same octagon for $(I^0_{jk} + H_j u_k)/I_{rated}$ with limit 1.

Here $u_k = (p_{ak}, p_{bk}, p_{ck}, q_{ak}, q_{bk}, q_{ck})$, $\kappa$ = `cycle_cost`,
$\gamma$ = `calendar_cost`, and $z_b = 100\,V^-_b/\lvert V^+_b\rvert$ is the negative sequence in
percent ($\lvert z_b\rvert$ = VUF). Tie-breaks: $10^{-4}$ CHF/kWh on $p^\pm$ and on
$\lvert p_j - P/3\rvert$ (phases stay balanced unless a grid term needs otherwise) and on $q^\pm$.

**Linearized power flow.** Constant sensitivities $g_i$, $G_b$, $H_j$ of the voltage
magnitudes, negative-sequence voltage and meter currents with respect to $u$: central
differences (±5 kW or kvar per coordinate) of the Torch power flow at 96 times of the
training windows, excluding held-out weeks, averaged (fixed-point linearization; Bolognani and Dörfler 2015, Bernstein
et al. 2018). 1 kvar injected on a phase raises its voltage by about 0.0018 pu, 1 kW
charged lowers it by about 0.0008 pu, and 10 kW on one phase moves the VUF by about 0.7 %.
Error against the exact power flow, random commands up to 11 kW and 11 kvar per phase at
256 times of 2024:

| Signal | p99 error | Max error | Mean change |
|---|---:|---:|---:|
| Voltage (pu) | 0.0016 | 0.0030 | 0.011 |
| VUF (%) | 0.15 | 0.27 | 0.66 |
| Loading (fraction) | 0.017 | 0.032 | 0.13 |

**Information and forecasts.** When it decides, an MPC knows the past intervals and the meter at
the start of the step, not the values over the step it controls. The idle signals over the
horizon, current step included, are forecast from their own past with the economic MPC
forecaster (`similar_days`, 6 days, 28 days of history). The node load of the current step is a
least-squares estimate from the start-of-step meter, the past loads and the calendar
(`replay.MeterForecast`), also used by the economic MPC and SAC. Each window uses only
its own completed intervals. The first reading fills missing lags. The forecast averages
available matching days and falls back to persistence when none are available.
`_perfect` variants use the true signals (upper reference). Versions before 2026-12-07 took the
true value of the current step, a 15-minute peek; their results are not comparable.

**Weights** (`objectives.weights` in `controllers/config.json`): $\lambda_V = 1000$ CHF per
pu·h, $\lambda_U = 100$ CHF per %·h, $\lambda_I = 1000$ CHF per unit·h. They are large
against the economic margin (about 1 CHF per day), so the grid term dominates and the cost
is secondary, an approximation of the constrained specialists of the research plan
(minimize the grid term with cost ≤ idle + budget). One specialist per objective
(`grid_voltage`, `grid_unbalance`, `grid_overload`) and one with all terms (`grid_all`).
These four interior policies and their perfect variants are now [archived](../.legacy/grid_mpc.py).
The active comparisons retain the economic MPC, its perfect reference and the four Edge policies.
See the [T4 audit](papers/j1-grid.md#5-auditoria-da-demanda-de-t4) before using the pilot costs.

**Solve.** HiGHS dual simplex, 0.1-0.3 s per step (6,432 variables, 12,768 inequality and
288 equality rows with all terms), 15-40 min per controller on the validation weeks.

## Edge MPC

The grid MPC above measures the interior of the node (house voltages, feeder negative
sequence). Paper 1 restricts the agents to the edge of the node in operation: busbar and T4
meter (information levels in `.planning/paper.md`). `EdgeMPC` is the same LP with the interior
idle signals estimated from the edge:

- Inputs, at each step: busbar voltage magnitudes (3) and negative sequence (2) and T4 meter
  currents per phase (6, real and imaginary parts over the rating), plus the calendar (6).
  Use the local phase A reference and reconstruct current angles from voltage and meter P/Q.
  Sample before acting at the current step and 1, 2 and 5 steps earlier, repeating the first
  observation for missing history within each window.
- Outputs: the idle signals over the step (node voltages, negative sequence, meter currents) in
  one MLP (two hidden layers of 128, ReLU, Adam 1e-3, 60 epochs, batch 256), fitted on the
  training windows of 2023 with the idle battery (cached in
  `results/<case>/cache/v3/grid_local_edge_estimator_<id>.pt`).
- The measured edge includes the BESS effect, which is removed with the constant sensitivities
  and the command held: idle edge ≈ measured edge − $J_{edge}\,u_{t-1}$. The estimate fills the
  current step and the electrical history of the `similar_days` forecast within the window.
  With insufficient history the forecast repeats the latest estimate. The economic MPC and
  Edge share the same causal node load forecast.

Pilot accuracy before the local phase reference and window history changes (idle battery):

| Signal | R² | Violations detected |
|---|---:|---:|
| Lowest house voltage (< 0.95) | 0.88 | 58 % |
| Highest house voltage (> 1.05) | 0.93 | 62 % |
| Highest feeder VUF (> 2 %) | 0.78 | 63 % |

With the edge over the controlled step itself, unknown when deciding, the same kind of MLP
detects about 90 %: most of the loss comes from not knowing the step yet,
not from seeing only the edge.

## Residual SAC

Own controller in `controllers/residual_sac/` (built on the SAC of `controllers/sac/`; config
`controllers/residual_sac/config.json`, train with `python -m controllers.residual_sac`, results in
`results/<case>/unbalance/residual_sac/`). The economic MPC sets the net power $P^{MPC}$ and the actor
output $z \in [-1,1]^5$ selects a feasible three-phase dispatch in two radial steps:

- [ResidualCollector](../controllers/residual_sac/collector.py) maps the first two coordinates onto
  the zero-sum plane around the balanced MPC command. Their maximum absolute value specifies the
  fraction of the distance to the first phase, aggregate or energy limit.
- The other three coordinates use the remaining kVA of each phase. A common radial scale respects
  the loss budget left after active transfers. Zero coordinates reproduce the balanced MPC.
- Reward: −100 CHF per %·h of VUF above 2 %, battery wear, and the stored energy the correction
  loses, at the mean buy price; scaled by 1/25.
- Immediate reward only ($\gamma = 0$), the last actor layer starts near zero (the MPC alone), and
  the MPC power is observed (`base_p_scaled`, 81 features). Edge observation only.
- The MPC runs live on the SoC of each lane in training and evaluation (`ResidualCollector`), so it
  follows the corrections; about 10 ms per MPC step.
- Training, validation and `compare_grid` use the same analytic map. Critics, replay and entropy
  use the five normalized coordinates (target entropy −5). Six-action checkpoints require retraining.
  [Dykstra](../tests/dykstra.py) and [SLSQP](../tests/test_residual_projection.py) serve only as test
  references. The radial map should leave no further clipping for the physical model.
- Variants (`variant` in the config): `residual` (no voltage penalty), `fixed` (grid MPC voltage weight) and `cmdp` (voltage excess as a
  constraint: a Lagrange multiplier $\lambda \leftarrow \max(0, \lambda + \alpha(\bar\varepsilon^V - B^V))$,
  `initial_multiplier` 1000 CHF/pu·h and `multiplier_lr` $\alpha$ = 2500, rises while the mean excess
  of the active training lanes exceeds the budget). The
  budget `voltage_budget` is the economic MPC voltage excess per active step on the training blocks.
  For 5bus_v3, 9.835170695 pu·h / 26976 gives 0.000364590 pu·h per step.
  Reproduce with `WINDOWS = "train"` and `python -m tools.compare_grid mpc`.
  Each training row logs the shared multiplier and its own lane's mean excess and budget gap.
- CMDP checkpoints and Optuna maximize the same score. Above budget it is minus the mean violation.
  Within budget it is π/2 − atan(specialist cost), using VUF, wear and the change in stored energy
  relative to the MPC. Terminal settlement stays in the reported adjusted cost.
- Set `OPTUNA = True` in `controllers/residual_sac/__main__.py` to tune actor and critic learning rates
  and (CMDP only) the multiplier learning rate. The default runs one training.
- `python -m tools.compare_grid residual_sac/<run> sac/<objective>/<run>` evaluates all seeds.
  `seeds.csv` and `statistics.csv` group results by run and architecture after aggregating windows.
- `residual_v1` and `residual_v2` (results below) were trained in `controllers/sac/residual.py` on an
  MPC schedule replayed on the node load from the initial SoC (code in commit 01f307a); 80 episodes,
  one seed, about 1 h on the laptop.

Residual RL follows Bouchkati et al. (2025, arXiv 2506.19353) and Liu et al. (2024,
arXiv 2408.06790).

## Results

Historical pilots below use the previous accounting and forecast protocol.

Validation weeks of 2023 (12 weeks, 8,064 steps), closed loop in the Torch environment, with the
information available when deciding. Runs of 2026-12-06 to 08 on the laptop
(`results/switzerland_5bus_v2/grid/comparisons/`).

| Controller | Cost | Voltage excess pu·h (time %) | VUF excess %·h (time %) | T4 peak loading (overload h) | Phases > 4.6 kVA (time %, peak kVA) |
|---|---:|---:|---:|---:|---:|
| Idle | 9,393.75 | 6.07 (14.1) | 118.7 (5.8) | 1.249 (1.75) | 0 |
| Economic MPC | 8,944.26 | 4.31 (11.8) | 116.7 (5.7) | 1.249 (2.00) | 0 |
| Volt-var / volt-watt | 9,360.64 | 4.50 (12.4) | 111.6 (5.5) | 1.249 (1.75) | 1.8, 9.2 |
| Phase balancing | 9,532.49 | 4.86 (12.2) | 0.24 (0.1) | 0.977 (0) | 34.4, 15.3 |
| Peak shaving | 9,541.04 | 6.06 (14.2) | 118.7 (5.8) | 1.246 (1.75) | 0 |
| Economic MPC + volt-var / volt-watt | 8,948.29 | 3.45 (10.7) | 97.1 (5.2) | 1.253 (1.50) | 1.2, 9.0 |
| Economic MPC + phase balancing | 8,984.95 | 3.92 (11.1) | 66.5 (3.2) | 1.087 (0.50) | 36.2, 16.4 |
| Grid MPC voltage | 8,941.48 | 4.05 (11.2) | 115.5 (5.7) | 1.249 (1.75) | 0.8, 16.7 |
| Grid MPC unbalance | 8,946.71 | 4.32 (11.7) | 114.6 (5.7) | 1.249 (1.75) | 0.3, 12.0 |
| Grid MPC overload | 8,927.54 | 4.17 (11.6) | 116.6 (5.7) | 1.249 (1.75) | 0, 2.7 |
| Grid MPC all | 8,927.24 | 3.95 (11.1) | 113.1 (5.7) | 1.249 (1.75) | 1.1, 16.7 |
| Edge MPC voltage | 8,943.25 | 2.20 (10.6) | 104.3 (5.6) | 1.289 (2.00) | 3.7, 16.7 |
| Edge MPC unbalance | 8,943.84 | 3.96 (11.4) | 26.2 (3.7) | 1.245 (1.75) | 2.0, 16.7 |
| Edge MPC overload | 8,931.16 | 4.43 (11.8) | 114.4 (5.7) | 1.059 (2.25) | 0.04, 8.5 |
| Edge MPC all | 8,932.11 | 2.06 (10.3) | 26.5 (3.7) | 1.130 (1.50) | 5.4, 16.7 |
| SAC unbalance `pilot_v1` | 9,409.57 | 6.08 (14.1) | 123.0 (6.0) | 1.249 (1.75) | 0.06, 7.1 |
| SAC unbalance `pilot_v2` | 9,411.38 | 6.14 (14.1) | 123.4 (6.0) | 1.249 (1.75) | 0.6, 14.4 |
| Residual SAC `residual_v1` | 8,998.26 | 4.65 (11.8) | 73.5 (3.9) | 1.152 (1.75) | 30.2, 14.6 |
| Residual SAC `residual_v2` | 9,521.42 | 81.95 (28.9) | 6.5 (0.9) | 1.184 (1.50) | 2.4, 13.4 |

Upper reference, with the true signals over the horizon:

| Controller | Cost | Voltage excess pu·h (time %) | VUF excess %·h (time %) | T4 peak loading (overload h) | Phases > 4.6 kVA (time %, peak kVA) |
|---|---:|---:|---:|---:|---:|
| Economic MPC, perfect | 8,779.48 | 4.00 (11.0) | 116.0 (5.7) | 1.249 (2.00) | 0 |
| Grid MPC voltage, perfect | 8,780.16 | 0.146 (4.8) | 97.1 (5.6) | 1.102 (1.25) | 6.5, 16.7 |
| Grid MPC unbalance, perfect | 8,779.67 | 3.49 (10.4) | 0.096 (0.1) | 1.090 (0.50) | 3.2, 16.7 |
| Grid MPC overload, perfect | 8,779.51 | 3.75 (11.1) | 115.0 (5.7) | 0.939 (0) | 0.01, 6.7 |
| Grid MPC all, perfect | 8,780.43 | 0.141 (4.5) | 0.42 (0.4) | 0.932 (0) | 8.6, 16.7 |

Weighted totals with the grid MPC weights (CHF; 100 per %·h, 1000 per pu·h, 1000 per unit·h):

| Controller | Cost + VUF | Cost + VUF + voltage + overload |
|---|---:|---:|
| Grid MPC all, perfect | 8,822 | 8,964 |
| Phase balancing | **9,556** | 14,415 |
| Residual SAC `residual_v2` | 10,170 | 92,229 |
| Edge MPC unbalance | 11,561 | 15,692 |
| Edge MPC all | 11,580 | **13,708** |
| Economic MPC + phase balancing | 15,640 | 19,596 |
| Residual SAC `residual_v1` | 16,353 | 21,125 |
| Economic MPC | 20,613 | 25,119 |
| Idle | 21,263 | 27,513 |

Observations:

- **Information decides the result.** With the true current step, the grid MPCs removed almost
  all violations; with past intervals only, the interior MPCs barely act (VUF 113-115 %·h). The
  edge MPCs do better than the interior ones because they also use the start-of-step
  measurement. The interior MPC is therefore no upper bound here; the perfect variants are.
- **The grid terms are almost free for an MPC:** every grid and edge MPC costs within 17 CHF of
  the economic MPC over 12 weeks.
- **Edge MPC all is the best on the combined objective:** 52 % less voltage excess and 77 % less
  VUF excess than the economic MPC, at 12 CHF less.
- **Phase balancing is the best on cost + VUF.** It almost removes the VUF excess without a model,
  but gives up arbitrage (about 590 CHF more than the economic MPC) and exceeds the 4.6 kVA
  phase spread 34 % of the time. On top of the economic MPC it keeps the cost and loses most of
  the effect (66.5 %·h).
- **SAC alone stayed near the idle battery; the residual SAC learned.** Base controller, reward,
  $\gamma$, initialization and training length changed together, so the gain cannot be attributed
  to the residual structure alone.
- **`residual_v2` lowers the VUF by breaking the voltage,** which is not in its reward: 6.5 %·h of
  VUF but 82 pu·h of voltage excess (idle 6.1), and 577 CHF more than the economic MPC. It beats
  the edge unbalance MPC on cost + VUF and loses to phase balancing. Large reactive power is the
  likely cause; not checked.
- **No controller reaches low VUF, low voltage excess and low cost** with the information
  available when deciding; with perfect information it is possible (8,964).

## Limitations

- Constant sensitivities: about 10-15 % error of the predicted change; the MPC is judged
  in the exact power flow, so the error shows in its results.
- The interior grid MPC does not use the start-of-step measurement for its grid signals, so it is
  not comparable one to one with the edge MPC and the SAC, which do.
- SAC results come from one seed, and the checkpoint was selected on the same validation weeks
  reported here, so they may be optimistic. The 2024 test year is reserved for the end.
- The forecast method and the terminal price were chosen with the 15-minute peek
  (`tests.mpc_forecast` to be rerun).
- The first step after a reset of the Torch environment differs from a continuous run
  (up to 0.005 pu); continuous runs match the idle cache exactly.
- Rule parameters are the standard defaults, not tuned on the training data.

## References

- IEEE Std 1547-2018, interconnection of distributed energy resources (volt-var, category B).
- VDE-AR-N 4105:2018, generators and storage connected to the LV network (4.6 kVA unbalance).
- Zeraati, Hamedani Golshan, Guerrero (2016), Distributed control of battery energy
  storage systems for voltage regulation in distribution networks with high PV
  penetration, IEEE Trans. Smart Grid.
- Weckx, Driesen (2015), Load balancing with EV chargers and PV inverters in unbalanced
  distribution grids, IEEE Trans. Sustainable Energy.
- Oudalov, Cherkaoui, Beguin (2007), Sizing and optimal operation of battery energy
  storage system for peak shaving application, IEEE PowerTech.
- Bolognani, Dörfler (2015), Fast power system analysis via implicit linearization of the
  power flow manifold, Allerton.
- Bernstein, Wang, Dall'Anese, Le Boudec, Zhao (2018), Load flow in multiphase distribution
  networks: existence, uniqueness, non-singularity and linear models, IEEE Trans. Power
  Systems.

References are quoted from memory; verify before citing in the paper.
