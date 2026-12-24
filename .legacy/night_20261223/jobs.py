"""Last round before the final grid: the open questions of .planning/noite-2026-12-22.md (longest runs first)."""
from night_20261222.jobs import job


FAST = dict(actor_lr=1e-3, critic_lr=1e-3)
JOBS = {
    # Does the faster actor also improve the residual? (3e-4: seeds 41 of round 3 and 40 of the first night)
    "ppo_mpc_cmdp_lr3": job("ppo", "mpc", "", variant="cmdp", actor_lr=1e-3),
    "ppo_mpc_cmdp_lr3_s40": job("ppo", "mpc", "", seed=40, variant="cmdp", actor_lr=1e-3),
    # SAC and TD3 with twice the steps, with the current and with faster learning rates
    "sac_hold_VUO_long": job("sac", "hold", "VUO", episodes=2.),
    "sac_hold_VUO_long_fast": job("sac", "hold", "VUO", episodes=2., **FAST),
    "td3_hold_VUO_long": job("td3", "hold", "VUO", episodes=2., logit_penalty=.01),
    "td3_hold_VUO_long_fast": job("td3", "hold", "VUO", episodes=2., logit_penalty=.01, **FAST),
    # Economic MPC with the loss margin + phase_balance: the fair rival, nothing to train
    "mpc_rule_margin": None,
    # Does the chosen SoC level with gamma 0.9 repeat?
    "ppo_target_VUO_g90_s40": job("ppo", "target", "VUO", gamma=.9, seed=40),
    "ppo_target_VUO_g90_s39": job("ppo", "target", "VUO", gamma=.9, seed=39),
    # Does the faster actor also help the specialists?
    "ppo_hold_U_lr3": job("ppo", "hold", "U", actor_lr=1e-3),
    "ppo_hold_V_lr3": job("ppo", "hold", "V", actor_lr=1e-3),
    "ppo_hold_U_lr3_s40": job("ppo", "hold", "U", actor_lr=1e-3, seed=40),
    "ppo_hold_V_lr3_s40": job("ppo", "hold", "V", actor_lr=1e-3, seed=40),
    # Does the agent need the last 8 steps, or only the current one?
    "ppo_hold_VUO_lr3_now": job("ppo", "hold", "VUO", actor_lr=1e-3, history_steps=1),
    "ppo_hold_VUO_lr3_now_s40": job("ppo", "hold", "VUO", actor_lr=1e-3, history_steps=1, seed=40),
}
