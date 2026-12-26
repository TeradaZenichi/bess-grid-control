# Local BESS controllers

Select the controller in [config.json](config.json) and configure training in [sac/config.json](sac/config.json). Each package `__init__.py` is its API (`Config`, `policy`, `trainer`, `main`). Train from the repository root with `python -c "from controllers import sac; sac.main()"` (also `td3`, `ppo`, `residual_sac`, `residual_td3`, `residual_ppo`).

The analytic policies use differentiable power flow during training. Use `analytic` for net power and radial corrections, `hold_analytic` for the SoC rule, or `residual_analytic` for the economic MPC. Only the direct policy learns a continuation value. Its replay updates the next SoC and keeps the remaining recorded features.

Direct SAC, TD3 and PPO opt into the same six coordinates with `settings={"action_mode": "structured"}`. Structured dispatch reserves one step of inverter losses before the radial correction. Set `loss_reserve=False` in the settings for the ablation. The checkpoint stores both options.

[Earlier controller reference](../.planning/docs/legacy/controllers.md) · [Experiments](../experiments/)
