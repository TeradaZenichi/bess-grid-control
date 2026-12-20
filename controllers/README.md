# Local BESS controllers

Select the controller in [config.json](config.json) and configure training in [sac/config.json](sac/config.json). Each package `__init__.py` is its API (`Config`, `policy`, `trainer`, `main`). Train from the repository root with `python -c "from controllers import sac; sac.main()"` (also `td3`, `ppo`, `residual_sac`, `residual_td3`, `residual_ppo`).

[Controller reference](../.planning/docs/controllers.md) · [Experiments](../experiments/)
