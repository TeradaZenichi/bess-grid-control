# J1 temporary net power limits (contract C). Plan only, evaluate frozen residual policies.
#
# Part 1 - select paired checkpoints from run_residual_*.py:
#   Compare autonomous training with mixed training (events in 50% of episodes).
#   Match algorithm, objectives, seed and training budget.
#
# Part 2 - prepare evaluation schedules independently of training:
#   Save 1-3 non-overlapping events per restricted day, lasting 15 minutes to 4 hours.
#   Limit charging, discharging or both, or set net P to zero. Save notice, start, end and bounds.
#
# Part 3 - evaluate all four combinations:
#   Run both policies with and without events on the same windows and initial SoC.
#   Deliver each schedule to the MPC via set_limits() at notice time. Keep SoC and history across events.
#
# Part 4 - report:
#   Compare executed net P with active bounds. Report peak deviation (kW), energy outside bounds (kWh),
#   recovery after expiry, cost and grid quality. Check whether mixed training hurts autonomous operation.
