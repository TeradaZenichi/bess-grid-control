# J1 ablations. Plan only, change one factor at a time.
#
# Part 1 - pair runs:
#   Reuse matching matrix runs. Keep seeds, 2023 windows, initial SoC and training budgets paired.
#
# Part 2 - learning:
#   Compare absolute and idle-relative bills for direct economic control. Score both on the actual bill.
#   Separately, compare TD3 with and without logit_penalty. Track actor saturation and physical clipping.
#
# Part 3 - dispatch:
#   Compare unbounded and radial corrections under the same battery limits. Measure net P deviations.
#   With radial dispatch, toggle the MPC loss margin. Track time without headroom, losses and cost.
#
# Part 4 - memory:
#   Compare current-only MLP, history MLP and GRU. Give both history models the same window.
#
# Part 5 - voltage:
#   Start with fixed economic + unbalance. Add voltage with a fixed weight or a CMDP multiplier.
#   Report paired differences in cost, voltage budget compliance, unbalance and overload.
