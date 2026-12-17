# BESS Grid Control

Learning agents for one battery (BESS) in a three-phase distribution network: SAC specialists per objective,
compared with an MPC baseline.

```powershell
git submodule update --init --recursive
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use Python 3.11+. Run `python train.py` to train SAC (or an Optuna study) and `python -m tools.compare_grid` to compare
the controllers (validation weeks or test year), both in the batched Torch environment. OpenDSS is the final cross-check
(`python -m tools.evaluate_controller`).

[BESS paper and experiments](docs/papers/j1-bess.md) · [Five-paper research plan](docs/papers/README.md)

[Experiments](experiments/) · [Controllers](docs/controllers.md) · [Grid baselines](docs/grid-baselines.md) · [Network](docs/network-diagram.md) · [Data](docs/data.md) · [Historical research plan](docs/research-plan.md)

[Hierarchical control contract](docs/hierarchical-control.md) · [Literature and validation plan](docs/hierarchical-validation.md) · [Hierarchical training, conflicts and LLMs](docs/hierarchical-training.md)
