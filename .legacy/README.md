# Legacy

Files kept for reference; nothing in the repository imports them and `unittest discover -s tests` does not run
them. Their imports still point to the old locations (`tools.`, `tests.`), so they may need edits to run.

- `grid_mpc.py`: MPCs with interior telemetry, replaced by the edge MPCs of `controllers/mpc/grid.py`.
- `build_pv_profile.py`, `test_fixed_pv.py`: PV profile of the first case `data/switzerland/5bus` (from
  `data/old/switzerland/pv/`); `5bus_v3` takes its PV from ERA5 (`tools.build_profiles`, `tools.build_5bus_v2`).
- `run_seeds.py`: seeds 42-44 of the direct SAC (`confirm_v1`, first `5bus` experiment).
- `train.py`: old root entry point of SAC training; replaced by `controllers.sac.main()` and `controllers/sac/hpo.py`.
- `audit_t4.py`: one-off check (2026-12-18) of the T4 measurements against the MPC caches; conclusion in
  `.planning/docs/papers/j1-grid.md`.
