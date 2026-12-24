"""Settings of each run by name."""
EPISODES = {"sac": 39, "td3": 39, "ppo": 156}
EVERY = {"sac": 8000, "td3": 8000, "ppo": 26000}  # steps between validations
TERMS = {"V": "voltage", "U": "unbalance", "O": "overload"}
BAND = dict(limits=(.3, .7), budget=.01, multiplier=1., rate=.001)


def job(algorithm, design, objective, seed=41, episodes=1., band=None, start_zero=False, base_only=0, scale=1., **settings):
    """objective: letters of TERMS, e.g. "U" or "VUO"."""
    night = dict(algorithm=algorithm, design=design, every=EVERY[algorithm], band=band, start_zero=start_zero,
                 base_only=base_only, scale=scale)
    default = {"hold": dict(gamma=0.), "target": dict(gamma=.99)}.get(design, {})
    terms = {} if design == "mpc" else dict(objectives=tuple(TERMS[k] for k in objective))
    return default | terms | dict(night=night, seed=seed, architecture="mlp", cpu_threads=3,
                                  num_training_episodes=int(EPISODES[algorithm] * episodes * (2 if design == "mpc" and algorithm != "ppo" else 1))) | settings


JOBS = {  # in order of importance
    # Which design solves the unbalance and keeps the voltage gain?
    "ppo_hold_U": job("ppo", "hold", "U"),
    "ppo_band_U": job("ppo", "direct", "U", band=BAND),
    "ppo_hold_V": job("ppo", "hold", "V"),
    "ppo_band_V": job("ppo", "direct", "V", band=BAND),
    "ppo_zero_U": job("ppo", "direct", "U", start_zero=True),
    "sac_hold_U": job("sac", "hold", "U"),
    "td3_hold_U": job("td3", "hold", "U", logit_penalty=.01),
    "ppo_hold_VUO": job("ppo", "hold", "VUO"),
    "ppo_target_V": job("ppo", "target", "V"),
    "sac_hold_V": job("sac", "hold", "V"),
    "td3_hold_V": job("td3", "hold", "V", logit_penalty=.01),
    # Does the best residual repeat with another seed?
    "ppo_mpc_cmdp_s40": job("ppo", "mpc", "", seed=40, variant="cmdp"),
    "ppo_mpc_free_s40": job("ppo", "mpc", "", seed=40, variant="residual"),
    # Single changes and second seeds
    "ppo_bandzero_U": job("ppo", "direct", "U", band=BAND, start_zero=True),
    "sac_hold_U_base": job("sac", "hold", "U", base_only=.1),
    "sac_hold_U_scale": job("sac", "hold", "U", scale=.5),
    "sac_hold_VUO": job("sac", "hold", "VUO"),
    "td3_hold_VUO": job("td3", "hold", "VUO", logit_penalty=.01),
    "ppo_target_VUO": job("ppo", "target", "VUO"),
    "ppo_hold_U_s40": job("ppo", "hold", "U", seed=40),
    "ppo_hold_V_s40": job("ppo", "hold", "V", seed=40),
    "ppo_hold_VUO_s40": job("ppo", "hold", "VUO", seed=40),
    "sac_direct_V_s40": job("sac", "direct", "V", seed=40),
    "ppo_direct_V_s40": job("ppo", "direct", "V", seed=40),
    "ppo_band_V_s40": job("ppo", "direct", "V", band=BAND, seed=40),
    "ppo_hold_VUO_lr": job("ppo", "hold", "VUO", actor_lr=1e-4),
    "ppo_hold_O": job("ppo", "hold", "O"),
    "sac_band_V": job("sac", "direct", "V", band=BAND),
    "td3_hold_U_nopen": job("td3", "hold", "U"),
    "ppo_hold_VUO_s39": job("ppo", "hold", "VUO", seed=39),
    # Second package (06:40): does the chosen SoC level repeat, and do more steps or a faster actor help?
    "ppo_target_VUO_s40": job("ppo", "target", "VUO", seed=40),
    "ppo_target_VUO_s39": job("ppo", "target", "VUO", seed=39),
    "ppo_hold_VUO_long": job("ppo", "hold", "VUO", episodes=2.),
    "ppo_target_VUO_long": job("ppo", "target", "VUO", episodes=2.),
    "ppo_hold_VUO_lr3": job("ppo", "hold", "VUO", actor_lr=1e-3),
    "ppo_target_U": job("ppo", "target", "U"),
    "ppo_target_VUO_g90": job("ppo", "target", "VUO", gamma=.9),
    "ppo_hold_U_s39": job("ppo", "hold", "U", seed=39),
    "ppo_hold_V_s39": job("ppo", "hold", "V", seed=39),
    "ppo_target_V_s40": job("ppo", "target", "V", seed=40),
    # Third package (07:45, started by after.py): does the faster actor repeat?
    "ppo_hold_VUO_lr3_s40": job("ppo", "hold", "VUO", actor_lr=1e-3, seed=40),
    "ppo_hold_VUO_lr3_s39": job("ppo", "hold", "VUO", actor_lr=1e-3, seed=39),
    "ppo_target_VUO_lr3": job("ppo", "target", "VUO", actor_lr=1e-3),
}
REPLACED = "ppo_hold_U_s39", "ppo_hold_V_s39", "ppo_target_V_s40"  # left out at 07:45 for the third package
