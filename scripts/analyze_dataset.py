"""Проверка качества данных и связь признаков с выработкой."""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401

from solarcast.data import TRAIN_STEP, WEATHER, Windows, check, prepare, read_table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/solar_new.csv")
    a = ap.parse_args()
    df = read_table(a.data)
    r = check(df)
    day = df[df.VAR178 > 0]
    r["day_mean_power"] = {int(z): round(float(v), 3) for z, v in day.groupby("zone").power.mean().items()}
    r["correlation_daylight"] = {WEATHER[k]: round(float(v), 2) for k, v in day[list(WEATHER)].corrwith(day.power).sort_values(key=abs, ascending=False).items()}
    data = prepare(a.data)
    r["windows"] = {s: len(Windows(data, s, step=TRAIN_STEP if s == "train" else None)) for s in ("train", "val", "test")}
    print(json.dumps(r, indent=2, ensure_ascii=False))
    out = Path("results/analysis")
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
