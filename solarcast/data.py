"""Набор GEFCom2014 (солнечная энергия): чтение, проверка, признаки и окна."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

HISTORY = 24  # часов истории
HORIZON = 24  # часов прогноза
TRAIN_STEP = 3  # начало обучающего окна через каждые 3 часа
ISSUE_HOUR = 10  # прогноз погоды ECMWF выпускается в 00:00 UTC, то есть в 10:00 по времени набора

WEATHER = {
    "VAR78": "жидкая вода в облаках", "VAR79": "лёд в облаках", "VAR134": "давление", "VAR157": "влажность",
    "VAR164": "облачность", "VAR165": "ветер U", "VAR166": "ветер V", "VAR167": "температура",
    "VAR169": "солнечная радиация у поверхности", "VAR175": "тепловая радиация", "VAR178": "солнечная радиация на верхней границе атмосферы",
    "VAR228": "осадки",
}
SPLITS = {  # границы целевых часов, без перемешивания
    "train": ("2012-04-02", "2013-07-01"),
    "val": ("2013-07-01", "2014-01-01"),
    "test": ("2014-01-01", "2014-07-02"),
}


def read_table(path) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"Нет файла {path}. Сначала выполните python scripts/download_data.py")
    df = pd.read_csv(path, parse_dates=["TIMESTAMP"])
    zones = [c for c in df.columns if c.startswith("ZONE_")]
    df["zone"] = df[zones].to_numpy().argmax(1) + 1
    return df.drop(columns=zones).rename(columns={"TIMESTAMP": "time", "POWER": "power"}).sort_values(["zone", "time"], ignore_index=True)


def check(df: pd.DataFrame) -> dict:
    """Проверка качества: пропуски, дубликаты, шаг времени, диапазон, выработка ночью."""
    step = df.groupby("zone").time.diff().dropna()
    night = df.VAR178 <= 0
    return {
        "rows": len(df), "zones": int(df.zone.nunique()), "from": str(df.time.min()), "to": str(df.time.max()),
        "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated(["zone", "time"]).sum()),
        "irregular_steps": int((step != pd.Timedelta(hours=1)).sum()),
        "out_of_range": int(((df.power < 0) | (df.power > 1.05)).sum()),
        "night_generation": int((night & (df.power > 0.01)).sum()), "zero_power_pct": round(100 * float((df.power == 0).mean()), 1),
    }


@dataclass
class SolarData:
    x: np.ndarray  # (зоны, время, признаки): погода + календарь + зона
    power: np.ndarray  # (зоны, время), доля установленной мощности
    raw: np.ndarray  # погода в исходных единицах
    time: pd.DatetimeIndex
    n_weather: int


def prepare(path, use_weather: bool = True) -> SolarData:
    df = read_table(path)
    zones = sorted(df.zone.unique())
    time = pd.DatetimeIndex(df[df.zone == zones[0]].time)
    raw = np.stack([df[df.zone == z][list(WEATHER)].to_numpy(np.float32) for z in zones])
    power = np.stack([df[df.zone == z].power.to_numpy(np.float32) for z in zones])
    train = np.asarray(time < SPLITS["train"][1])
    mean, std = raw[:, train].mean((0, 1)), raw[:, train].std((0, 1))  # только обучающий период
    weather = np.clip((raw - mean) / std, -10, 10)
    h, d = 2 * np.pi * time.hour.to_numpy() / 24, 2 * np.pi * time.dayofyear.to_numpy() / 365.25
    calendar = np.stack([np.sin(h), np.cos(h), np.sin(d), np.cos(d)], 1).astype(np.float32)
    parts = [np.repeat(calendar[None], len(zones), 0)]
    parts.append(np.repeat(np.eye(len(zones), dtype=np.float32)[:, None], len(time), 1))
    if use_weather:
        parts.insert(0, weather)
    return SolarData(np.concatenate(parts, -1), power, raw, time, len(WEATHER) if use_weather else 0)


def origins(time: pd.DatetimeIndex, split: str, step: int | None = None) -> np.ndarray:
    """Индексы первого прогнозируемого часа. Все 24 часа прогноза лежат внутри выборки.

    step = None – только момент выпуска прогноза погоды (для проверки): иначе часть
    целевых часов описывалась бы прогнозом, которого в этот момент ещё нет.
    step = n – каждое n-е начало окна (для обучения, чтобы увеличить число примеров).
    """
    lo, hi = np.searchsorted(time, pd.to_datetime(SPLITS[split]))
    s = np.arange(max(lo, HISTORY), hi - HORIZON + 1)
    return s[::step] if step else s[time[s - 1].hour == ISSUE_HOUR]


class Windows(Dataset):
    """x: (48, F) – 24 часа истории и 24 часа прогноза; y: (24,) выработка.

    Первые два признака: выработка (в будущем – ноль) и отметка «будущее».
    """

    def __init__(self, data: SolarData, split: str, step: int | None = None):
        self.data = data
        self.items = [(z, int(s)) for z in range(len(data.power)) for s in origins(data.time, split, step)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        z, s = self.items[i]
        d = self.data
        known = np.zeros((HISTORY + HORIZON, 2), np.float32)
        known[:HISTORY, 0] = d.power[z, s - HISTORY : s]
        known[HISTORY:, 1] = 1
        x = np.concatenate([known, d.x[z, s - HISTORY : s + HORIZON]], 1)
        return torch.from_numpy(x), torch.from_numpy(d.power[z, s : s + HORIZON])
