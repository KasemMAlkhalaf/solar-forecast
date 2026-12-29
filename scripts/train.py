"""Обучение и итоговая оценка. Лучшая эпоха выбирается по MAE на валидации."""
import argparse
import csv
import time
from pathlib import Path

import _path  # noqa: F401
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from solarcast.data import TRAIN_STEP, Windows, prepare
from solarcast.engine import pick_device, predict, save_result, seed_everything
from solarcast.metrics import report
from solarcast.models import build_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", help="путь к данным вместо указанного в конфигурации")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    t, label = cfg["train"], Path(a.config).stem
    out = Path("runs") / f"{label}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(a.seed)
    device = pick_device()
    data = prepare(a.data or cfg["data"]["path"], cfg["data"]["use_weather"])
    train, val, test = Windows(data, "train", step=TRAIN_STEP), Windows(data, "val"), Windows(data, "test")
    loader = DataLoader(train, t["batch_size"], shuffle=True, drop_last=len(train) > t["batch_size"])
    model = build_model(cfg["model"], train[0][0].shape[-1]).to(device)
    print(f"{label}: {sum(p.numel() for p in model.parameters()):,} параметров, {len(train)} обучающих окон, {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, t["epochs"])
    best, best_epoch = np.inf, 0
    with open(out / "history.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_mae", "val_mae_day", "seconds"])
        for epoch in range(1, t["epochs"] + 1):
            model.train()
            start, losses = time.time(), []
            for x, y in loader:
                loss = (model(x.to(device)) - y.to(device)).abs().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            sched.step()
            mae = report(predict(model, val, device), data, val)["светлое время"]["mae"]
            log.writerow([epoch, f"{np.mean(losses):.5f}", f"{mae:.5f}", f"{time.time() - start:.1f}"])
            f.flush()
            print(f"эпоха {epoch}: train MAE {np.mean(losses):.4f}, val MAE {mae:.4f}")
            if mae < best:
                best, best_epoch = mae, epoch
                torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, out / "best.pt")
            elif epoch - best_epoch >= t["patience"]:
                break
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["model"])
    pred = predict(model, test, device)
    np.save(out / "test_pred.npy", pred)
    print(f"Лучшая эпоха {best_epoch}, val MAE {best:.4f}")
    save_result(out.name, label, a.seed, report(pred, data, test))


if __name__ == "__main__":
    main()
