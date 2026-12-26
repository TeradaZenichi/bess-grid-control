"""Writes jobs.json, most important first; the running queue reads the file again before each start."""
import json
from pathlib import Path

E, V, U, O = "economic", "voltage", "unbalance", "overload"
ALL, VUO = [E, V, U, O], [V, U, O]
JOBS = {}
FAST = dict(update_every=8, warmup_steps=0, num_training_episodes=40, validate_every=4000)  # exact gradient
VALUE = dict(update_every=8, warmup_steps=0, critic_lr=1e-3)


def job(name, kind, names, **settings):
    JOBS[f"{name}_s{settings['seed']}"] = kind, names, settings


for algorithm in ("sac", "td3"):
    job(f"{algorithm}_wv0_st_EVUO", algorithm, ["Structured", "WaterValue"], objectives=ALL, seed=41, gamma=0.)
job("apg_lb_EVUO", "residual_td3", ["LearnedBase", "Analytic"], seed=41, **FAST)
job("sac_lb_EVUO", "residual_sac", ["LearnedBase"], seed=41)
job("sac_wv0_EVUO", "sac", ["WaterValue"], objectives=ALL, seed=41, gamma=0.)
job("va_E", "td3", ["ValueAnalytic"], objectives=[E], seed=41, **VALUE)
job("va_EVUO", "td3", ["ValueAnalytic"], objectives=ALL, seed=40, **VALUE)
job("apg_lb_lr_EVUO", "residual_td3", ["LearnedBase", "Analytic"], seed=41, **FAST | dict(actor_lr=1e-3, update_every=4))
job("apg_residual_EO", "residual_td3", ["Analytic"], objectives=[E, O], seed=41, **FAST)
for term, letter in ((V, "V"), (O, "O"), (U, "U")):  # plain agents of the package, pilots of run_*.py
    job(f"sac_E{letter}", "sac", [], objectives=[E, term], seed=41)
job("va_slow_EVUO", "td3", ["ValueAnalytic"], objectives=ALL, seed=41, **VALUE | dict(actor_lr=1e-4, tau=.002))
job("apg_lb_EVUO", "residual_td3", ["LearnedBase", "Analytic"], seed=40, **FAST)
job("apg_hold_VUO", "hold_td3", ["Analytic"], objectives=VUO, seed=40, **FAST)
job("apg_residual_EVUO", "residual_td3", ["Analytic"], seed=40, **FAST)
job("td3_EO", "td3", [], objectives=[E, O], seed=41)
job("sac_wv0_E", "sac", ["WaterValue"], objectives=[E], seed=41, gamma=0.)
for term, letter in ((V, "V"), (O, "O"), (U, "U")):
    job(f"va_E{letter}", "td3", ["ValueAnalytic"], objectives=[E, term], seed=41, **VALUE)
job("sac_long_st_dec_EVUO", "sac", ["Structured", "Decomposed"], objectives=ALL, seed=41, num_training_episodes=80, critic_lr=1e-3)
Path(__file__).with_name("jobs.json").write_text(json.dumps(JOBS, indent=1))
