# BESS Grid Control

Learning agents for one battery (BESS) in a three-phase distribution network: SAC specialists per objective,
compared with an MPC baseline.

```powershell
git submodule update --init --recursive
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use Python 3.11+. Run `python train.py` to train SAC (or an Optuna study) and `python test.py` to compare
the controllers on the test year, both in the batched Torch environment. OpenDSS is the final cross-check
(`python -m tools.evaluate_controller`).

[Experiments](experiments/) · [Controllers](docs/controllers.md) · [Grid baselines](docs/grid-baselines.md) · [Network](docs/network-diagram.md) · [Data](docs/data.md) · [Research plan](docs/research-plan.md)
