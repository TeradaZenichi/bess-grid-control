# BESS Grid Control

Local battery control with SAC and rule-based policies in a three-phase distribution network.

```powershell
git submodule update --init --recursive
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Use Python 3.11+. Run `python train.py` to train SAC with Torch on CPU,
`python main.py` to simulate in OpenDSS or `python test.py` to evaluate in OpenDSS.
SAC training uses only the batched Torch environment; OpenDSS is used for simulation and evaluation.

[Experimental results](docs/sac-progress.md) · [Controllers](docs/controllers.md) · [Network](docs/network-diagram.md) · [Data](docs/data.md) · [Research plan](docs/research-plan.md)
