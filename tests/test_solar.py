import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solarcast import data as D
from solarcast.metrics import report, scores
from solarcast.models import build_model


@pytest.fixture(scope="session")
def path(tmp_path_factory):
    """Синтетический файл в формате solar_new.csv за весь период набора."""
    t, rng = pd.date_range("2012-04-02 01:00", "2014-07-01", freq="h"), np.random.default_rng(0)
    sun = np.clip(np.sin(np.pi * (t.hour.to_numpy() - 6) / 12), 0, None)
    sun[(t.hour < 6) | (t.hour > 18)] = 0
    parts = []
    for z in range(2):
        cloud = rng.random(len(t))
        df = pd.DataFrame({k: rng.normal(size=len(t)) for k in D.WEATHER})
        df["VAR164"], df["VAR178"], df["VAR169"] = cloud, 1000 * sun, 1000 * sun * (1 - 0.7 * cloud)
        df.insert(0, "TIMESTAMP", t)
        df["POWER"] = 0.8 * sun * (1 - 0.7 * cloud)
        df["ZONE_1"], df["ZONE_2"] = float(z == 0), float(z == 1)
        parts.append(df)
    p = tmp_path_factory.mktemp("d") / "solar.csv"
    pd.concat(parts).to_csv(p, index=False)
    return p


def test_quality(path):
    c = D.check(D.read_table(path))
    assert c["zones"] == 2 and c["missing"] == c["duplicates"] == c["irregular_steps"] == 0


def test_splits_do_not_overlap(path):
    d = D.prepare(path)
    last = -1
    for s in ("train", "val", "test"):
        o = D.origins(d.time, s, 1)
        assert o[0] > last
        last = o[-1] + D.HORIZON - 1


def test_evaluation_starts_after_weather_issue(path):
    d = D.prepare(path)
    assert set(d.time[D.origins(d.time, "test")].hour) == {D.ISSUE_HOUR + 1}


def test_scaling_uses_train_only(path):
    d = D.prepare(path)
    train = np.asarray(d.time < D.SPLITS["train"][1])
    assert abs(d.x[:, train, 7].mean()) < 1e-3


def test_future_power_is_hidden(path):
    d = D.prepare(path)
    x, y = D.Windows(d, "test")[0]
    assert x.shape[0] == 48 and y.shape == (24,)
    assert (x[24:, 0] == 0).all() and (x[24:, 1] == 1).all() and (x[:24, 1] == 0).all()


def test_weather_can_be_removed(path):
    a, b = D.prepare(path), D.prepare(path, use_weather=False)
    assert a.x.shape[-1] - b.x.shape[-1] == len(D.WEATHER)


def test_metrics(path):
    s = scores(np.array([1.0, 2.0]), np.array([0.0, 2.0]))
    assert s["mae"] == 0.5 and s["rmse"] == pytest.approx(0.5**0.5) and s["r2"] == pytest.approx(0.5)
    d = D.prepare(path)
    w = D.Windows(d, "test")
    y = np.stack([w[i][1].numpy() for i in range(len(w))])
    r = report(y, d, w)
    assert r["светлое время"]["mae"] == 0 and r["светлое время"]["n"] < r["все часы"]["n"]


@pytest.mark.parametrize("cfg", [dict(name="lstm", hidden=16), dict(name="transformer", dim=16, heads=2, layers=1)])
def test_models_learn(path, cfg):
    torch.manual_seed(0)
    d = D.prepare(path)
    w = D.Windows(d, "train")
    x, y = (torch.stack(v) for v in zip(*[w[i] for i in range(0, len(w), 8)]))
    m = build_model(cfg, x.shape[-1])
    opt, first = torch.optim.Adam(m.parameters(), 0.01), None
    for _ in range(60):
        loss = (m(x) - y).abs().mean()
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert m(x).shape == y.shape and loss.item() < 0.5 * first
