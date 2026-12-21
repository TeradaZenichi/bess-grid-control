"""How to set the environment and the objective before a training.

Every controller reads controllers/config.json; a settings dict overrides any of its keys for one run.
Choose TASK and run: python example.py
"""
from controllers import residual_sac, sac
from controllers.base import Config, shared_case
from controllers.objectives import Objectives


TASK = "sac"  # "sac" (direct SAC) or "residual" (residual SAC on top of the economic MPC)

# 1. Environment: the case (network, demand, PV, prices) and the battery in it.
ENVIRONMENT = {"case_path": "data/switzerland/5bus_v3/config.json", "bess_id": "b1"}

# 2. Objective: weights of the grid terms (CHF per pu.h of voltage, %.h of VUF, unit.h of T4 overload) and VUF limit.
OBJECTIVE_SETTINGS = {"objective_settings": {"weights": {"voltage": 1000.0, "unbalance": 100.0, "overload": 1000.0},
                             "vuf_max_pct": 2.0}}

# 3. What each training optimizes.
OBJECTIVES = ("economic",)  # direct SAC: any tuple in controllers.objectives.COMBINATIONS
VARIANT = "cmdp"  # residual SAC (always U): "residual", "fixed" (+ V penalty) or "cmdp" (V as a constraint)

settings = ENVIRONMENT | OBJECTIVE_SETTINGS | {"num_training_episodes": 2}  # short run for the example
config = Config.controller("sac", settings)
case = shared_case(config.case_path)
bess = next(item.config for item in case.bess if item.id == config.bess_id)
print("terms and weights of E + V + U + O:", Objectives(config, case, bess).grid())  # what the Torch reward can sum

if TASK == "sac":
    sac.trainer(settings | {"objectives": OBJECTIVES}).train()
else:
    residual_sac.trainer(settings | {"variant": VARIANT}).train()
