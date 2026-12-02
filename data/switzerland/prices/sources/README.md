# Price sources

- `spot_ch_day_ahead_2023_2024.csv`: hourly day-ahead price of the Swiss bidding zone
  (EUR/MWh, interval start in UTC), from the Energy-Charts API
  (`https://api.energy-charts.info/price?bzn=CH`), data Bundesnetzagentur | SMARD.de,
  licence CC BY 4.0. Downloaded 2026-12-02 in quarterly requests.
- ewz retail tariff (city of Zurich, households <= 60 MWh/year, ewz.natur, Rp./kWh excl.
  VAT; high tariff Mon-Sat 06-22 h): 2023 25.85 / 15.10, 2024 27.90 / 17.35. Sources: ewz
  "Netznutzungs- und Energietarife 2023" and "Stromtarife 2024" tariff sheets.
- ewz feed-in for solar (EEA tariff, excl. VAT): 8.50 HT / 4.45 NT energy + 5.00 guarantee
  of origin (2024 sheet "Vergütung Stromrücklieferung Stadt Zürich"); 2023 average 13
  Rp./kWh announced by ewz.
