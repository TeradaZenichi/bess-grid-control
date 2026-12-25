# J1 annual evaluation and OpenDSS verification. Plan only.
#
# Part 1 - freeze the experiment:
#   Select controllers and settings on 2023 validation data. Record prior pilot use of 2024.
#
# Part 2 - closed-loop Torch evaluation:
#   Use tools.compare_grid with WINDOWS = "test" for continuous 2024, including every final seed.
#   Preserve SoC and history across months. Settle terminal energy once.
#
# Part 3 - open-loop BESS replay in OpenDSS:
#   Use tools.verification.evaluate_controller with evaluation.replay set to the selected run and seed.
#   Replay requested per-phase P/Q with matching timestamps, profiles and initial SoC.
#   Let OpenDSS advance its own state without feeding measurements back to the actor.
#
# Part 4 - compare simulators:
#   Check executed P/Q, SoC, voltage, unbalance, loading and cost. Report peak errors and aggregate differences.
#   Flag any change to the conclusions. Replay checks physical agreement, not closed-loop policy transfer.
