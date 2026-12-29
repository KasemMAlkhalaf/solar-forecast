"""Рисунки: сравнение моделей и примеры прогноза для ясного и облачного дня."""
import argparse
from pathlib import Path

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare import load
from solarcast.data import Windows, prepare
from solarcast.metrics import context

NAMES = {"naive": "Прошлые сутки", "random_forest": "Случайный лес", "lstm": "LSTM", "transformer": "Transformer"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/solar_new.csv")
    ap.add_argument("--run", default="runs/transformer_seed0")
    a = ap.parse_args()
    out = Path("results/figures")
    out.mkdir(parents=True, exist_ok=True)

    df = load()
    g = df[df.part == "светлое время"].groupby("model").mae.mean()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    keys = [k for k in NAMES if k in g]
    for i, k in enumerate(keys):
        pairs = [(0, k, "#D98E22")] if k == "naive" else [(-0.2, k + "_noweather", "#9FB3C8"), (0.2, k, "#1F4E79")]
        for dx, m, color in pairs:
            if m in g:
                ax.bar(i + dx, g[m], 0.38, color="#D98E22" if k == "naive" else color)
                ax.text(i + dx, g[m] + 0.001, f"{g[m]:.3f}".replace(".", ","), ha="center", fontsize=10)
    ax.set_xticks(range(len(keys)), [NAMES[k] for k in keys])
    ax.set_ylabel("MAE, доля мощности")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#9FB3C8", "#1F4E79")], labels=["без погоды", "с погодой"], frameon=False)
    fig.savefig(out / "models.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    pred_path = Path(a.run) / "test_pred.npy"
    if not pred_path.exists():
        return
    data = prepare(a.data)
    w, pred = Windows(data, "test"), np.clip(np.load(pred_path), 0, None)
    y, day, cloud = context(data, w)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, i, title in zip(axes, (int(cloud.argmin()), int(cloud.argmax())), ("Самый ясный день теста", "Самый облачный день теста")):
        z, s = w.items[i]
        t = data.time[s : s + 24]
        ax.plot(range(24), y[i], color="#222222", label="измерения")
        ax.plot(range(24), pred[i], color="#D98E22", label="прогноз")
        ax.set_title(f"{title}: {t[0]:%d.%m.%Y}, станция {z + 1}", fontsize=11)
        ax.set_xticks(range(0, 24, 4), [f"{h:02d}:00" for h in t.hour[::4]])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Доля мощности")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=180, bbox_inches="tight")
    print("Рисунки:", out)


if __name__ == "__main__":
    main()
