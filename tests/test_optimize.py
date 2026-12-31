"""参数自动应用与回退的测试。路径用 monkeypatch 隔离，不碰生产配置。"""

from __future__ import annotations

import pytest

from stock_analysis import optimize
from stock_analysis.config import load_settings
from stock_analysis.service import PredictionService


@pytest.fixture()
def service(tmp_path, monkeypatch) -> PredictionService:
    # 隔离真实 settings.yaml 与历史文件
    monkeypatch.setattr(optimize, "SETTINGS_PATH", tmp_path / "settings.yaml")
    monkeypatch.setattr(optimize, "HISTORY_PATH", tmp_path / "param_history.json")
    (tmp_path / "settings.yaml").write_text(
        "prediction:\n  coverage: 0.8\n  band_width: 0.0\n  max_position: 0.5\n",
        encoding="utf-8",
    )

    settings = load_settings()
    settings.data.provider = "mock"
    settings.database.path = str(tmp_path / "t.db")
    return PredictionService.from_settings(settings)


def test_apply_and_rollback(service, tmp_path):
    pred = service.settings.prediction
    assert pred.coverage == 0.8
    assert pred.band_width == 0.0

    r = optimize.apply_params(service, 0.85, 0.15, reason="test")
    assert r["applied"] is True
    assert pred.coverage == 0.85
    assert pred.band_width == 0.15

    text = (tmp_path / "settings.yaml").read_text(encoding="utf-8")
    assert "coverage: 0.85" in text
    assert "band_width: 0.15" in text

    hist = optimize.history()
    assert len(hist) == 1
    assert hist[0]["coverage_before"] == 0.8
    assert hist[0]["coverage_after"] == 0.85

    rb = optimize.rollback(service)
    assert rb["rolled_back"] is True
    assert pred.coverage == 0.8
    assert pred.band_width == 0.0
    assert optimize.history() == []

    text = (tmp_path / "settings.yaml").read_text(encoding="utf-8")
    assert "coverage: 0.8" in text


def test_apply_noop(service):
    r = optimize.apply_params(service, 0.8, 0.0, reason="noop")
    assert r["applied"] is False


def test_rollback_empty(service):
    r = optimize.rollback(service)
    assert r["rolled_back"] is False
    assert r["reason"]
