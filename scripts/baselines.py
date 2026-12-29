"""Базовые прогнозы: значение за тот же час прошлых суток и случайный лес."""
import argparse

import _path  # noqa: F401
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from solarcast.data import HORIZON, Windows, prepare
from solarcast.engine import save_result
from solarcast.metrics import report


def table(data, windows):
    """Одна строка на прогнозируемый час: признаки часа, выработка сутки назад, последнее значение."""
    rows = [np.column_stack([data.x[z, s : s + HORIZON], data.power[z, s - HORIZON : s], np.full(HORIZON, data.power[z, s - 1]), np.arange(1, HORIZON + 1)])
            for z, s in windows.items]
    return np.concatenate(rows), np.concatenate([data.power[z, s : s + HORIZON] for z, s in windows.items])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/solar_new.csv")
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for suffix, weather in (("", True), ("_noweather", False)):
        data = prepare(a.data, weather)
        test, train = Windows(data, "test"), Windows(data, "train")
        if weather:
            naive = np.stack([data.power[z, s - HORIZON : s] for z, s in test.items])
            save_result("naive", "naive", None, report(naive, data, test))
        rf = RandomForestRegressor(a.trees, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=a.seed)
        rf.fit(*table(data, train))
        pred = rf.predict(table(data, test)[0]).reshape(-1, HORIZON)
        save_result(f"random_forest{suffix}_seed{a.seed}", f"random_forest{suffix}", a.seed, report(pred, data, test))


if __name__ == "__main__":
    main()
