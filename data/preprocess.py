from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

SUM_COLUMNS = [
    "global_active_power", "global_reactive_power",
    "sub_metering_1", "sub_metering_2", "sub_metering_3",
]
MEAN_COLUMNS = ["voltage", "global_intensity"]
WEATHER_COLUMNS = ["RR", "NBJRR1", "NBJRR5", "NBJRR10", "NBJBROU"]


def load_power(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, sep=";", na_values="?", low_memory=False)
    data.columns = data.columns.str.lower()
    data["date"] = pd.to_datetime(
        data.pop("date") + " " + data.pop("time"), dayfirst=True
    )
    numeric = SUM_COLUMNS + MEAN_COLUMNS
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data = data.set_index("date").sort_index()
    data[numeric] = data[numeric].interpolate(method="time", limit_direction="both")
    daily = pd.concat([
        data[SUM_COLUMNS].resample("D").sum(),
        data[MEAN_COLUMNS].resample("D").mean(),
    ], axis=1)
    daily["sub_metering_remainder"] = (
        daily["global_active_power"] * 1000 / 60
        - daily[["sub_metering_1", "sub_metering_2", "sub_metering_3"]].sum(axis=1)
    )
    return daily


def load_weather(path: Path, start: pd.Timestamp, end: pd.Timestamp):
    weather = pd.read_csv(path, sep=";", low_memory=False)
    stations = weather[["NUM_POSTE", "NOM_USUEL", "LAT", "LON"]].drop_duplicates().dropna()
    distance = ((stations.LAT - 48.78) ** 2
                + ((stations.LON - 2.29) * math.cos(math.radians(48.78))) ** 2)
    station = stations.loc[distance.idxmin()]
    weather = weather[weather.NUM_POSTE == station.NUM_POSTE].copy()
    weather["month"] = pd.to_datetime(weather.AAAAMM.astype(str), format="%Y%m")
    weather = weather[(weather.month >= start.to_period("M").to_timestamp())
                      & (weather.month <= end.to_period("M").to_timestamp())]
    weather = weather.set_index("month")[WEATHER_COLUMNS].apply(pd.to_numeric, errors="coerce")
    weather["RR"] = weather["RR"] / 10.0
    return weather, station.to_dict()


def build_dataset(power_path: Path, weather_path: Path) -> tuple[pd.DataFrame, dict]:
    daily = load_power(power_path)
    weather, station = load_weather(weather_path, daily.index.min(), daily.index.max())
    daily["month"] = daily.index.to_period("M").to_timestamp()
    daily = daily.join(weather, on="month").drop(columns="month")
    daily[WEATHER_COLUMNS] = daily[WEATHER_COLUMNS].interpolate(limit_direction="both")
    daily["rr_daily"] = daily["RR"] / daily.index.days_in_month
    daily["dow_sin"] = np.sin(2 * np.pi * daily.index.dayofweek / 7)
    daily["dow_cos"] = np.cos(2 * np.pi * daily.index.dayofweek / 7)
    daily["year_sin"] = np.sin(2 * np.pi * daily.index.dayofyear / 365.25)
    daily["year_cos"] = np.cos(2 * np.pi * daily.index.dayofyear / 365.25)
    return daily, station


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--power", default="household_power_consumption.txt")
    parser.add_argument("--weather", default="MENSQ_01_previous-1950-2024.csv")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--test-days", type=int, default=365)
    args = parser.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    data, station = build_dataset(Path(args.power), Path(args.weather))
    if len(data) <= args.test_days + 90:
        raise ValueError("Not enough data for the test split and a 90-day input window")
    train, test = data.iloc[:-args.test_days], data.iloc[-args.test_days:]
    train.to_csv(out / "train.csv", index_label="date")
    test.to_csv(out / "test.csv", index_label="date")
    (out / "data_info.json").write_text(json.dumps({
        "train_rows": len(train), "test_rows": len(test),
        "train_end": str(train.index.max()), "test_start": str(test.index.min()),
        "weather_station": station,
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Created {out/'train.csv'} ({len(train)} rows) and {out/'test.csv'} ({len(test)} rows)")


if __name__ == "__main__":
    main()
