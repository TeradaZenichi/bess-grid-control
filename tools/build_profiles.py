"""Build the sourced profiles of the Swiss cases: ewz tariff and weather-based PV per kWp.

Run from the repository root:  python -m tools.build_profiles
- data/switzerland/prices/ewz_2023_2024.csv: ewz (city of Zurich) household tariff
  ewz.natur, CHF/kWh excl. VAT, high tariff Mon-Sat 06-22 h local time; feed-in for solar
  = energy + guarantee of origin of the ewz EEA tariff (sources in prices/sources/README.md).
- data/switzerland/pv/pv_era5_zurich_1kwp.csv: AC kW of a 1 kWp system (south, 35 deg) from
  ERA5 weather (Open-Meteo, cached in pv/sources/), pvlib PVWatts. Method of
  ray-aguiar/bess-edge-controller tools/scripts/generate_profiles.py: hourly beam and diffuse
  disaggregated with clear-sky weights at 5-minute midpoints, averaged to 15 minutes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/switzerland"
TIMEZONE = "Europe/Zurich"
SITE = {"latitude": 47.3769, "longitude": 8.5417, "altitude": 408.0}  # Zurich, representative site
TILT, AZIMUTH, ALBEDO = 35.0, 180.0, 0.2
GAMMA_PDC, SYSTEM_LOSS, INVERTER_EFFICIENCY = -0.004, 0.14, 0.96

BUY = {2023: (0.2585, 0.1510), 2024: (0.2790, 0.1735)}  # (high, low) ewz.natur total excl. VAT
SELL = {2023: (0.1350, 0.0945), 2024: (0.1350, 0.0945)}  # 8.50/4.45 energy + 5.00 guarantee of origin;
# 2023 sheet not found: ewz announced an average of 13 Rp./kWh (8 + 5) from 2023, so the 2024 sheet is used.


def timeline():
    stamps = pd.read_csv(DATA / "5bus/unbalanced_demand.csv", usecols=["timestamp"])["timestamp"]
    return stamps, pd.DatetimeIndex(pd.to_datetime(stamps, utc=True))


def tariff(stamps, index):
    local = index.tz_convert(TIMEZONE)
    high = (local.day_of_week < 6) & (local.hour >= 6) & (local.hour < 22)
    years = local.year
    buy = np.where(high, [BUY[y][0] for y in years], [BUY[y][1] for y in years])
    sell = np.where(high, [SELL[y][0] for y in years], [SELL[y][1] for y in years])
    return pd.DataFrame({"timestamp": stamps, "price_per_kwh": buy, "sell_price_per_kwh": sell})


def disaggregate(hourly, shape, hour_end):
    """Spread each hourly mean with a clear-sky shape, keeping the hourly mean."""
    mean_shape = shape.groupby(hour_end).transform("mean")
    weights = shape.div(mean_shape.where(mean_shape > 0)).fillna(0.0)
    return pd.Series(hourly.reindex(hour_end).to_numpy(), index=shape.index) * weights


def pv_per_kwp(index):
    payload = json.loads((DATA / "pv/sources/open_meteo_era5.json").read_text(encoding="utf-8"))
    weather = pd.DataFrame(payload["hourly"]).set_index("time")
    weather.index = pd.to_datetime(weather.index, utc=True)  # radiation: mean of the hour ending at the stamp
    fine = pd.date_range(index[0], index[-1] + pd.Timedelta(minutes=15), freq="5min", inclusive="left") + pd.Timedelta(seconds=150)
    hour_end = fine.floor("h") + pd.Timedelta(hours=1)
    location = pvlib.location.Location(**SITE, tz=TIMEZONE)
    position = location.get_solarposition(fine)
    clear = location.get_clearsky(fine, solar_position=position)
    cosine = np.cos(np.radians(position["apparent_zenith"])).clip(lower=0.0)
    beam = disaggregate(weather["direct_radiation"], clear["dni"] * cosine, hour_end)
    diffuse = disaggregate(weather["diffuse_radiation"], clear["dhi"], hour_end)
    dni = beam.div(cosine.where(cosine > 0)).fillna(0.0)
    poa = pvlib.irradiance.get_total_irradiance(
        TILT, AZIMUTH, position["apparent_zenith"], position["azimuth"], dni, beam + diffuse, diffuse,
        model="haydavies", albedo=ALBEDO, dni_extra=pvlib.irradiance.get_extra_radiation(fine))["poa_global"].clip(lower=0.0)
    meteo = weather[["temperature_2m", "wind_speed_10m"]]
    meteo = meteo.reindex(meteo.index.union(fine)).interpolate("time").loc[fine]
    cell = pvlib.temperature.faiman(poa, meteo["temperature_2m"], meteo["wind_speed_10m"], u0=25.0, u1=6.84)
    dc = pvlib.pvsystem.pvwatts_dc(poa, cell, 1000.0, GAMMA_PDC).clip(lower=0.0) * (1 - SYSTEM_LOSS)
    ac = pvlib.inverter.pvwatts(dc, pdc0=1000.0 / INVERTER_EFFICIENCY, eta_inv_nom=INVERTER_EFFICIENCY)
    ac = ac.where(position["apparent_elevation"] > 0, 0.0)
    return (ac.resample("15min").mean().reindex(index) / 1000.0).clip(0.0, 1.0)


def main():
    stamps, index = timeline()
    prices = tariff(stamps, index)
    prices.to_csv(DATA / "prices/ewz_2023_2024.csv", index=False)
    pv = pv_per_kwp(index)
    pd.DataFrame({"timestamp": stamps, "pv_kw_per_kwp": pv.round(5).to_numpy()}).to_csv(
        DATA / "pv/pv_era5_zurich_1kwp.csv", index=False)
    years = index.tz_convert(TIMEZONE).year
    for year in (2023, 2024):
        print(year, "PV yield kWh/kWp", round(float(pv[years == year].sum() * 0.25), 1),
              "| mean buy", round(float(prices.price_per_kwh[years == year].mean()), 4))


if __name__ == "__main__":
    main()
