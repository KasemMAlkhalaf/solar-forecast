"""Сводная таблица: среднее ± отклонение по запускам с разными seed."""
import argparse
import json
from pathlib import Path

import pandas as pd


def load(folder="results") -> pd.DataFrame:
    rows = []
    for path in sorted(Path(folder).glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        rows += [dict(model=r["model"], part=k, **m) for k, m in r["test"].items()]
    if not rows:
        raise SystemExit("Нет результатов. Сначала выполните scripts/baselines.py и scripts/train.py")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", help="только одна часть теста, например «светлое время»")
    a = ap.parse_args()
    df = load()
    for part, d in df.groupby("part", sort=False):
        if a.part and part != a.part:
            continue
        print(f"\n**{part}**\n\n| Модель | Запусков | MAE | RMSE | R² |\n|---|---|---|---|---|")
        for model, g in sorted(d.groupby("model"), key=lambda g: g[1].mae.mean()):
            cells = [f"{g[m].mean():.4f}" + (f" ± {g[m].std():.4f}" if len(g) > 1 else "") for m in ("mae", "rmse", "r2")]
            print("|", " | ".join([model, str(len(g)), *cells]), "|")


if __name__ == "__main__":
    main()
