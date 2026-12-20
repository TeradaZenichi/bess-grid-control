# BESS Grid Control

Learning agents for one battery (BESS) in a three-phase distribution network: SAC specialists per objective,
compared with an MPC baseline.

```powershell
git submodule update --init --recursive
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use Python 3.11+. Run `python -c "from controllers import sac; sac.main()"` (or `residual_sac`, `td3`, `ppo`, ...) to train (or `main(optuna=True)` for an Optuna study) and `python -m tools.compare_grid` to compare
the controllers (validation weeks or test year), both in the batched Torch environment. OpenDSS is the final cross-check
(`python -m tools.verification.evaluate_controller`).

[BESS paper and experiments](.planning/docs/papers/j1-bess.md) · [Five-paper research plan](.planning/docs/papers/README.md)

[Experiments](experiments/) · [Controllers](.planning/docs/controllers.md) · [Grid baselines](.planning/docs/grid-baselines.md) · [Network](.planning/docs/network-diagram.md) · [Data](.planning/docs/data.md) · [Historical research plan](.planning/docs/research-plan.md)

[Hierarchical control contract](.planning/docs/hierarchical-control.md) · [Literature and validation plan](.planning/docs/hierarchical-validation.md) · [Hierarchical training, conflicts and LLMs](.planning/docs/hierarchical-training.md)
