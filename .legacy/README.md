# Legacy

Files kept for reference; nothing in the repository imports them and `unittest discover -s tests` does not run
them. Their imports still point to the old locations (`tools.`, `tests.`), so they may need edits to run.

- `grid_mpc.py`: MPCs with interior telemetry, replaced by the edge MPCs of `controllers/mpc/grid.py`.
- `build_pv_profile.py`, `test_fixed_pv.py`: PV profile of the first case `data/switzerland/5bus` (from
  `data/old/switzerland/pv/`); `5bus_v3` takes its PV from ERA5 (`tools.build_profiles`, `tools.build_5bus_v2`).
- `run_seeds.py`: seeds 42-44 of the direct SAC (`confirm_v1`, first `5bus` experiment).
- `train.py`: old root entry point of SAC training; replaced by `controllers.sac.main()` and `controllers/sac/hpo.py`.
- `pilot_audit.py`, `pilot_reserve.py`: analysis of `results/pilots/pilot_20261220_230958` (seed 41) and the test of an
  energy reserve that led to `loss_margin` of `controllers/residual_sac/residual.py`; the checkpoints of that pilot
  need the code of commit `02758b0`.
- `pilot_dell.py` (round 1 and base of the others), `pilot_round2.py` (TD3 and SAC diagnosis), `pilot_round3.py` (residuals
  with `loss_margin`), `pilot_objectives.py` (round 4: direct V, U and O), `pilot_gamma.py` (round 5: gamma 0.99): training
  pilots of 2026-12-20 to 22, results in `.planning/docs/legacy/pilotos-dell-07.md`. They import each other and expect the
  repository root as the current folder; replaced by the two folders below.
- `night_20261222/`, `night_20261223/`: temporary variants of SAC, TD3 and PPO (they extend `controllers/`, which they do
  not change) and their queues; the second reuses the first. Start with `python .legacy/run_night.py` from the repository
  root. Results in `results/night/`, notes in `.planning/docs/legacy/noite-2026-12-22.md` and `noite-2026-12-23.md`.
- `audit_t4.py`: one-off check (2026-12-18) of the T4 measurements against the MPC caches; conclusion in
  `.planning/docs/legacy/j1-grid.md`.
