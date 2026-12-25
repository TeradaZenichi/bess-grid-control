# J1 transfer across batteries, nodes and networks. Plan only.
#
# Part 1 - select finalists on 2023 validation data:
#   Save source settings, checkpoints and seeds. Use one controlled BESS per case.
#
# Part 2 - define target cases:
#   Vary battery capacity, active power and inverter rating, then move the same battery from T4 to other nodes.
#   Include an independent feeder. Run idle and local references to measure the available improvement.
#
# Part 3 - transfer without retraining:
#   Load frozen weights with the target battery, meter, observation scales and physical limits.
#   Keep the same local inputs. Record any target-specific calibration of forecasts or estimators.
#
# Part 4 - compare training strategies:
#   Repeat with policies trained on physical parameters sampled once per episode.
#   Use the same held-out targets and seeds. Report feasibility separately from cost and grid quality.
