# PowerFlow Torch Environment implementation plan

## Reference and repository setup

The reference is `powerflow-opendss-environment` at
`0a229689685936bcdad491c09c68590068f312ce` in
`bess-grid-control` at `dd9948f`. The existing OpenDSS checkout
was already initialized. The Torch environment lives in its own repository
and is pinned in the parent as the `torch_environment/` submodule.

## Reference contracts

| Area | Behavior to preserve |
| --- | --- |
| `backend.py`, `network.py`, `simulation.py` | Compile DSS, use the source in ideal mode, and disable automatic controls. Network mode determines phase labels and voltage bases. Fixed transformers use winding connections and taps. Loads are model-1 PQ in the normal voltage range. Terminal branch powers are positive into the element. |
| `data.py` | Demand and price/PV timestamps align exactly and have constant spacing. Demand phase suffixes, load-bus mapping, PV phase profiles and absolute episode offsets determine electrical injections. Configure total network kVA independently of each phase's local line-to-neutral voltage base. |
| `actions.py`, `controller_actions.py` | Total P/Q divides equally across connected phases. Independent phase commands require per-phase dispatch and exact phase keys. BESS/EVSE P is positive when charging, PV P is positive when generating, and public Q is positive when injecting. Convert to the element sign once. For delta, each dispatch phase names a winding leg. |
| `elements.py` | BESS clips Q and then P against per-phase kVA, enforces separate total charge and discharge limits, and spends shared stored energy on quadratic Q losses. Shared SoC integrates `dt * (eta_charge * charge - discharge / eta_discharge - inverter_loss)`. PV limits available P, uses fixed PF or voltage droop, gives Q priority at the kVA boundary and accounts for reactive losses and optional night consumption. |
| `evse.py` | Session overlap determines interval-average AC power. ASAP and controlled operation use different setpoint and Q rules. V2G enforces minimum SoC, restores the energy requirement, and accounts for conversion losses. Carry-in from an ASAP session can be reconstructed at the reset timestamp. Controlled carry-in requires action history and is rejected by the reference. |
| `microgrid_env.py`, `step_state.py` | Reset prepares a pre-action snapshot without integrating storage. Each step validates commands, executes an electrical solve with the new action, settles the executed interval, then solves the next pre-action snapshot with updated exogenous inputs and held setpoints. PV droop may require repeated solves at either snapshot. An error rolls back physical state and history before forcing a reset. There is no next decision snapshot on termination. |
| `states.py`, `gym_adapter.py` | Named observations contain the timestamp, pre-action voltages, current exogenous data and previous measured dispatch. Local views have explicit device and feature allowlists. Gym converts selected paths to a flat vector and exposes the executed state at termination. Compact step info still reports the same rewards. |
| `rewards.py`, `tariffs.py`, `diagnostics.py` | Global cost settles actual feeder import/export using buy/sell price and duration. Scoped node and device costs settle executed powers at distinct meters, with optional local rates. Tariff forecasts respect publication time. Controller weights, scales, teacher objectives, VUF, thermal and voltage violations have separate meanings. Diagnostics do not clip actions. |

The parent SAC collector uses `reset`, `observe_controller`, `compose_actions`,
`step(full_info=False)` and the controller-specific reward. It keeps a
chronological observation history and distinguishes early truncation from
physical termination for bootstrapping. Preserve those semantics, the replay
budget, update ratio and chronological split. Use OpenDSS independently to
validate policies. The 2024 test split stays out of configuration selection.

Likely hot spots are repeated electrical solves, per-element DSS reads/writes,
Python assembly of nested observations and diagnostics, and stepping each
scenario in a separate process. The earlier 112 transitions/s is contextual.
The new benchmark must report initialization, steady-state simulation, and
what each timed operation includes.

## Implementation sequence

1. Extract fixed passive Y primitives, buses, voltage bases, source and thermal
   metadata once. Map variable PQ injections to two-terminal wye/delta legs.
   Form a reduced per-unit Z-Bus system. Reject unsupported components at
   compilation instead of treating them as equivalent impedances.
2. Validate the isolated solver against solved OpenDSS snapshots for case5,
   case13, case34, case123 and the active Swiss MV/LV network. Check voltage
   magnitude (max 0.0001 pu), angle, branch terminal P/Q and current, loss,
   feeder exchange, VUF and nodal residual. Distinguish model limits and
   reference convergence from solver convergence. Compare FP64 and FP32.
3. After that gate, port devices incrementally with scalar reference tests.
   Keep the vector hot path device-resident. Use separate pre-action and
   executed snapshots. Validate named/compact observations, reset masks,
   terminal states, diagnostics, rewards and EV carry-in against the reference.
4. Benchmark the solver and equivalent full transitions separately. Measure CPU,
   CUDA, and XPU only where actually available. Compare eager and compiled
   execution and detail what happens to accuracy if precision changes.
5. Integrate the validated backend into the parent SAC collector and maintain
   OpenDSS evaluation. Complete publication and registration when authorized.

## Execution status

- Preparation and reference analysis completed.
- The compiler and isolated Z-Bus solver passed the FP64 snapshot gate on
  all five networks. Maximum voltage error was 7.77e-6 pu across 60 snapshots.
  FP32 failed the KCL and terminal-flow checks on case34 and case123. See
  [solver validation](../torch_environment/docs/solver-validation.md).
- Batched BESS, PV inverter droop, EVSE and V2G, independent episode masks,
  named and Gym adapters, local tariffs and reward terms have CPU parity
  coverage. The Torch physics uses a constant-PQ domain of 0.5–2 pu for
  connected devices with nonzero power. Cases outside that domain fail
  explicitly instead of assuming OpenDSS's voltage-dependent fallback.
- Dense split-real and dense complex execution were compared with CSR.
  Benchmarks record component timings, compile/setup costs, convergence and
  memory. Inductor compilation was blocked by the absence of MSVC `cl`.
  See [benchmarks](../torch_environment/docs/benchmarks.md).
- The opt-in SAC collector uses the same feature order, action coordinates,
  scoped reward and chronological windows for the three-phase BESS policy.
  It keeps the existing SAC learner, MLP and GRU, with replay on the selected
  Torch device. Validation and checkpoints continue to use OpenDSS. Rollout
  batching changes the ordering of concurrent scenarios, so policy RNG
  trajectories differ even with the same seed. The 2024 test period remains
  outside training and configuration selection.

The current development installation reports PyTorch `2.15.0+cpu` with CUDA
and XPU unavailable. A backend dispatch test on CPU does not certify an
accelerator. Long training comparisons and CUDA/XPU certification remain
open. Direct mutation of OpenDSS
reward callbacks and per-step objective overrides are outside the tensor
interface.

## Run the parent integration

Install the editable package from the `bess-grid-control` root.

```text
python -m pip install -e "./torch_environment[dss]"
```

To try Torch on CPU, set `environment` to `torch`, `device` to `cpu`,
`num_envs` to `8` and `dtype` to `float64` in `controllers/sac/config.json`.
Then run `python train.py`.

`environment=opendss` remains the default. Torch requires the three-phase
BESS feature contract with local branch and grid features. It uses up to
`num_envs` eligible windows and preserves their step counts. Complete
side-by-side policy comparisons on validation windows before drawing
conclusions about learned performance.
