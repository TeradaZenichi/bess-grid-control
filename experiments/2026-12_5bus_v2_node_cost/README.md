# 5bus_v2, `node_cost`: invalid first run (December 2026)

**Do not use these results.** The node cost scope was only the BESS busbar `bus_004_lv`.
In `5bus_v2` the houses and residential EVs sit on the feeder nodes, so the busbar holds
only the BESS: the idle node load was 0 kW, the MPC selection saw costs of ~0, and the
Optuna study `sac_v1` (46 complete, 39 pruned trials, best -0.0049 per step) learned to
stay almost idle (buying at >= 0.151 and selling at <= 0.135 never pays).

Fixed afterwards: the node is the T4 meter, the busbar and the four feeder nodes settled
as one meter (`controllers.base.node_scope`, `node_cost` parameter `aggregate` in both
environments). Rerun the MPC selection and the study. The MPC uses a new per-BESS
cache for the transformer meter load.

## Corrected run (sac_v2)

BESS node costs are settled at the T4 transformer meter.

- MPC selected `forecast=similar_days`, `forecast_days=6` and `terminal_price=0.18`.
- Adjusted validation costs were **9,393.76** for idle, **8,826.02** for MPC and **8,779.48** for MPC with a perfect forecast.
- Optuna recorded **41 complete** and **51 pruned** trials.
- Best trial **62** achieved **-1.1114885273134363** with `one_minus_gamma=0.002666767584504252`, `nsteps=1`, `replay_buffer_size=100000`, `critic_lr=0.0003124082736118752`.

The [MPC summary](mpc_selection_fixed/summary.txt) is a UTF-8 copy of the corrected local output, saved as `results/mpc_selection_5bus_v2.txt`. The [trial export](optuna_sac_v2/trials.csv) records the Optuna study.
