"""流水线的核心行为测试。

全部使用 mock 合成数据，离线、可复现，不依赖网络。
"""

from __future__ import annotations

from datetime import date

import pytest

from stock_analysis.config import (
    StatModelConfig,
    compute_config_hash,
    load_settings,
)
from stock_analysis.predict import derive_position
from stock_analysis.schemas import Stage
from stock_analysis.service import PredictionService


@pytest.fixture(scope="module")
def service() -> PredictionService:
    settings = load_settings()
    settings.data.provider = "mock"
    settings.database.path = "data/test_stock_analysis.db"
    return PredictionService.from_settings(settings)


def test_config_hash_stable_and_distinct():
    cfg = StatModelConfig(name="a")
    assert compute_config_hash(cfg) == compute_config_hash(StatModelConfig(name="a"))
    assert compute_config_hash(cfg) != compute_config_hash(
        StatModelConfig(name="a", momentum_window=10)
    )


def test_registry_caches_instance(service):
    first = service.registry.get("stat-baseline")
    second = service.registry.get("stat-baseline")
    assert first is second


def test_predict_single_symbol(service):
    symbol_cfg = service.settings.find_symbol("600519")
    calendar = service.provider_for(symbol_cfg.market).calendar
    target = calendar.next_trade_date(date(2026, 12, 25))
    prediction = service.predict(symbol_cfg, target, Stage.OVERNIGHT)

    assert prediction.symbol == "600519"
    assert prediction.target_date == target
    assert prediction.range.high.point >= prediction.range.low.point
    assert 0.0 <= prediction.up_probability <= 1.0
    assert 0.0 <= prediction.position.ratio <= service.settings.prediction.max_position


def test_predict_pool_returns_all_symbols(service):
    target = date(2026, 12, 28)
    predictions = service.predict_pool(target, Stage.OVERNIGHT, persist=False)
    assert len(predictions) == len(service.settings.symbols)


def test_position_increases_with_probability():
    positions = [derive_position(p, 0.02, 0.5).ratio for p in (0.4, 0.55, 0.7, 0.9)]
    assert positions == sorted(positions)


def test_prediction_persisted(service):
    symbol_cfg = service.settings.find_symbol("000001")
    calendar = service.provider_for(symbol_cfg.market).calendar
    target = calendar.next_trade_date(date(2026, 12, 25))
    service.predict(symbol_cfg, target, Stage.OVERNIGHT, persist=True)
    saved = service.store.list_predictions(target_date=target.isoformat())
    assert any(p.symbol == "000001" for p in saved)


def test_backtest_produces_metrics(service):
    from stock_analysis.backtest import Backtester

    metrics = Backtester(service).run(
        service.settings.find_symbol("600519"),
        date(2025, 1, 1),
        date(2025, 6, 30),
    )
    assert metrics.samples > 0
    assert 0.0 <= metrics.high_coverage <= 1.0
    assert 0.0 <= metrics.low_coverage <= 1.0
    assert metrics.high_mape >= 0.0
    assert metrics.low_mape >= 0.0