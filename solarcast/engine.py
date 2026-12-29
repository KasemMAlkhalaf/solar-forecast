"""Общие функции обучения и сохранения результатов."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, windows, device) -> np.ndarray:
    model.eval()
    return np.concatenate([model(x.to(device)).cpu().numpy() for x, _ in DataLoader(windows, 512)])


def save_result(name: str, label: str, seed, result: dict):
    path = Path("results") / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"model": label, "seed": seed, "test": result}, indent=1, ensure_ascii=False), encoding="utf-8")
    m = result["светлое время"]
    print(f"{name}: MAE {m['mae']:.4f}, RMSE {m['rmse']:.4f}, R² {m['r2']:.3f} (светлое время, тест)")
