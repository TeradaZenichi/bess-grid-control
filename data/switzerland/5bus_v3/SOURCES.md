# 5bus_v3: sources, parameters and assumptions

Paper case (high-PV future scenario). Same as `5bus_v2` except the MV PV, which now runs at
a fixed power factor of 0.95 absorbing reactive power (`5bus_v2`: unity power factor).
Every input has a citable source or a declared assumption. Generated with
`python -m tools.build_profiles` (tariff, PV per kWp) and `python -m tools.build_5bus_v2`
(network, devices, `pv.csv`) from the repository root.

## Inputs

| Component | Value | Source or assumption |
|---|---|---|
| Demand | 13-15 houses per MV bus, 15 min, 2023-2024 (`../5bus/unbalanced_demand.csv`) | `zurich-load-demand`, dataset of Kaiser et al. (2026), Zenodo doi:10.5281/zenodo.21398769, arXiv 2607.19294; split over the feeder nodes by `network.load_bus_map` shares (houses per node). Reproduced bit for bit by `python -m tools.build_demand` (generator commit 14f42c9; meters, scaling and phases in `../5bus/unbalanced_demand_meter_allocation.json`). The generator keeps only meters with higher mean demand by day than by night, so none of the 77 meters with net injection (PV behind the meter) is drawn: no double counting of rooftop PV |
| MV network | 5 buses, 11 kV; transformers 400 kVA (bus 2), 250 kVA (buses 3, 5), **125 kVA (bus 4)** | typical sizing; T4 125 kVA chosen as a network at its limit (small rural transformer): declared |
| Substation | 1.02 pu (OLTC setpoint), 50 Hz | declared; chosen in the screening of `.planning/definitive-case.md` |
| LV feeders | 2 per transformer, 2 segments of 150 m, NAYY 4x150 SE | R1 = 0.206 ohm/km, 275 A in ground (Faber datasheet); X1 = 0.08 ohm/km, R0 = 4 R1, X0 = 4 X1 typical values: declared |
| Rooftop PV | 90% of the houses, 3-12 kWp; single-phase up to 3.6 kVA, three-phase above | high-PV future scenario: declared. The 3.6 kVA single-phase limit is set by each Swiss utility's connection rules (ESTI registration threshold; forum and utility practice 3.6-3.7 kVA, 16 A); Germany uses 4.6 kVA (VDE-AR-N 4105). Not found in a national standard: declared |
| MV PV | 600 kWp at `bus_005`, fixed power factor 0.95 absorbing reactive power (`power_factor` -0.95, inverter 631.6 kVA so P is not limited), no curtailment | declared scenario (feeder export); Swiss utilities' technical conditions for generation plants (based on the VSE recommendation NA/EEA-CH) ask converter plants for reactive power within cos phi 0.95, fixed cos phi, cos phi(P) or Q(U) chosen by the DSO (e.g. SAK, "Technische Bedingungen Energieerzeugungsanlagen"). With unity power factor (`5bus_v2`) `bus_005` stays above 1.05 pu 16-17 % of the time |
| PV profile | 1 kWp, south, 35 deg tilt, Zurich (47.3769 N, 8.5417 E, 408 m); 1,216 (2023) and 1,165 (2024) kWh/kWp | ERA5 hourly weather from Open-Meteo (CC BY 4.0), request in `../pv/sources/weather_request.json`; pvlib 0.16 PVWatts, Hay-Davies, Faiman; system losses 14%, inverter 96%, gamma -0.4%/K; method of `ray-aguiar/bess-edge-controller` |
| Buy tariff | ewz.natur households, CHF/kWh excl. VAT, high Mon-Sat 06-22 h: 2023 0.2585 / 0.1510, 2024 0.2790 / 0.1735 | ewz "Netznutzungs- und Energietarife 2023" (Internet Archive copy) and "Stromtarife 2024"; see `../prices/sources/README.md` |
| Sell price | 0.1350 high / 0.0945 low (energy 0.0850 / 0.0445 + 0.05 guarantee of origin) | ewz EEA solar feed-in sheet valid in 2024, also used for 2023 (2023 sheet not found; ewz announced an average of 0.13 from 2023): declared |
| Spot price (scenario) | CH day-ahead, hourly, EUR/MWh | Energy-Charts API, data Bundesnetzagentur / SMARD.de, CC BY 4.0 (`../prices/sources/`) |
| EVs | 24 EVSEs, ASAP charging; chargers >= 50 kW on the busbar, the others along the feeders | GridCharge / ChargePlace Scotland sessions mapped to the case timeline (`.planning/docs/ev-support.md`); 120 kWh battery and target SoC 1.0 assumed |
| BESS | `b1` at `bus_004_lv` (busbar): 100 kWh, 40 kW, 50 kVA, efficiencies 95% / 95% on the net cell power, SoC 10-100%, initial 50%; power moved between phases goes through the DC link with an inverter efficiency of 97.5% per conversion (typical European efficiency of three-phase battery inverters, 97-98%; to verify against a datasheet) | design choice; on the busbar the node cost stays linear in BESS power |

## Degradation cost (`controllers/config.json`, `degradation`)

Linear, so the MPC LP and the replay stay exact; same terms in the Torch reward
(`throughput`, `soc_reserve`) through `controllers.base.wear_terms`.

- `cycle_cost` = 0.025 CHF per kWh discharged from the cells = R / (N DoD) with R ~ 120
  per kWh (cells and modules only; BNEF pack price US$115/kWh in 2024, stationary
  US$70/kWh in 2025), N = 6,000 cycles (Pylontech US5000 datasheet, > 6,000 cycles at
  25 C), DoD 0.8. Charged as 0.0125 per kWh of cell throughput (charge + discharge).
  Sensitivity: 0, 0.0125, 0.025, 0.05.
- `calendar_cost` = 0.00089 CHF per kWh of capacity and hour, per unit of SoC above
  `calendar_soc` = 0.5. LFP calendar model of Naumann et al., J. Energy Storage 17 (2018)
  153-169, doi:10.1016/j.est.2018.01.019: loss (%) = k_ref k_T(T) k_SoC(SoC) sqrt(t), with
  k_ref = 0.0012571 %/sqrt(s), Ea = 17.126 kJ/mol, T_ref = 298.15 K,
  k_SoC = 2.8575 (SoC - 0.5)^3 + 0.60225 (parameters as tabulated by Butt and Li, arXiv
  2609.40092). Assumptions: 25 C, life of 15 years (mean rate of the sqrt(t) law over the
  life), end of life at 20% capacity loss, cubic SoC term replaced by its chord between
  0.5 and 1 (slope 0.714 per unit SoC). Extra loss rate 1.49e-4 %/h per unit SoC, valued at
  R / 20% = 6 CHF per kWh of capacity per % -> 8.9e-4.
- Effect: holding 100 kWh at 100% SoC costs ~0.045 CHF/h; one full cycle ~2.3 CHF; ewz
  peak/off-peak arbitrage earns ~0.087 per kWh discharged, so the battery still cycles daily.
- Replacement price in CHF for Switzerland not found (only global pack prices and
  installed system prices CHF 590-800/kWh, which include parts that do not wear): declared.

## Hashes (SHA-256)

```
a574d9d61fe593f6e317877ed81a713425c7c41827ce08cc62c86222cd6c7207  5bus_v3/config.json
395cab11258af78aa4c045b80b902f49c7a5ad84fe598b0d8117c4a97d969ff9  5bus_v3/devices.json
1c9a553f6ab7ee5e85bb6ec14669a7c6fb4c8792ea339a81c9261d9a34963955  5bus_v3/dss/Master.dss
8b55493ff649f055aef4a44c062a1d9fba80df0b5763b09bd6b8d745358824b0  5bus_v3/pv.csv
9118d070e01b046b258b6b8393b82f1e1d5f34d1717010c3c2aae6d589b60b53  5bus/unbalanced_demand.csv
76d3f61144a658ee5aa457b59bebe6cc2fb7fb4bcbbb73456df9a67a17836e8a  prices/ewz_2023_2024.csv
9013b502104dc3d62854a68ff9478a9f9071d64506f1f0cb7bde72e53c742b7e  prices/sources/spot_ch_day_ahead_2023_2024.csv
3df9402317e62e0dd7f9454f0792f9ac8b88f77c2a56d2056a512c0eae3323ab  pv/pv_era5_zurich_1kwp.csv
78749593a45202cf9de1b144c1c1b00f8eb15a60dd1e75ebeb2ea6dbff6c86b5  pv/sources/open_meteo_era5.json
cbf59b557f9014a4d035cf400a5bb3505de3e25b61a9f395bd706b52b0b61630  pv/sources/weather_request.json
626ec2a865a2fd8b37b4aefaca05c0fe5f34b621be57a80b12af6d62be8b6937  ../EV/ev_sessions.csv
c9ce2a5409a463c352ad0b268de69f5a1c10d6309dfd18951846643693acbaa2  ../EV/evse_connections.csv
```

Paths relative to `data/switzerland/`. Check with `sha256sum` (Git Bash) from that folder.
