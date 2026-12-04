# Archived inputs

- `gridcharge-data/` (not versioned): source downloads and auditing pipeline used by
  `../EV/support/` to regenerate the EV sessions.
- `switzerland/pv/pv_generation_Switzerland.csv`: normalized solar shape of
  `../switzerland/5bus/pv.csv` (`python -m tools.build_pv_profile`).
- `switzerland/123bus/`: IEEE 123-bus network, candidate for multi-node cases.

Other historical datasets were removed; they remain in the git history (tag
`exp-5bus-node-cost-v1`).
