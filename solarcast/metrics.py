"""MAE, RMSE и R² в долях установленной мощности, отдельно для светлого времени."""
import numpy as np

from .data import HORIZON, Windows


def scores(pred, y) -> dict:
    if len(y) == 0:
        return {"mae": None, "rmse": None, "r2": None, "n": 0}
    e = pred - y
    var = ((y - y.mean()) ** 2).sum()
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e**2).mean())),
            "r2": float(1 - (e**2).sum() / var) if var > 0 else None, "n": int(len(y))}


def context(data, windows: Windows):
    """Для каждого окна: истинная выработка, светлые часы, средняя дневная облачность."""
    y, day, cloud = [], [], []
    for z, s in windows.items:
        t = slice(s, s + HORIZON)
        light = data.raw[z, t, 10] > 0  # радиация на верхней границе атмосферы
        y.append(data.power[z, t])
        day.append(light)
        cloud.append(data.raw[z, t, 4][light].mean())
    return np.stack(y), np.stack(day), np.array(cloud)


def report(pred, data, windows) -> dict:
    """Прогнозы ограничиваются нулём снизу: выработка не бывает отрицательной."""
    pred = np.clip(pred, 0, None)
    y, day, cloud = context(data, windows)
    lead = np.broadcast_to(np.arange(1, HORIZON + 1), y.shape)
    masks = {
        "светлое время": day, "все часы": np.ones_like(day),
        "первые 12 ч": day & (lead <= 12), "13–24 ч": day & (lead > 12),
        "ясно (облачность < 0,3)": day & (cloud[:, None] < 0.3), "облачно (> 0,7)": day & (cloud[:, None] > 0.7),
    }
    return {k: scores(pred[m], y[m]) for k, m in masks.items()}
