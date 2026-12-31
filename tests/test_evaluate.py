"""预测准确性回顾（回填 + 统计）的测试。全部用 mock 数据，离线。"""

from __future__ import annotations

from datetime import date

import pytest

from stock_analysis.config import load_settings
from stock_analysis.evaluate import Evaluator
from stock_analysis.schemas import Market, Stage
from stock_analysis.service import PredictionService


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> PredictionService:
    settings = load_settings()
    settings.data.provider = "mock"
    settings.database.path = str(tmp_path_factory.mktemp("eval") / "eval.db")
    return PredictionService.from_settings(settings)


def _make_past_prediction(service: PredictionService, target: date):
    symbol_cfg = service.settings.find_symbol("600519")
    calendar = service.provider_for(symbol_cfg.market).calendar
    as_of = calendar.previous_trade_date(target)
    return service.predict(
        symbol_cfg, target, Stage.OVERNIGHT, as_of=as_of, persist=True
    )


def test_backfill_and_accuracy(service):
    target = date(2026, 12, 25)  # 周五，一个已经过去的交易日
    _make_past_prediction(service, target)

    evaluator = Evaluator(service)
    result = evaluator.backfill()
    assert result["filled"] == 1

    report = evaluator.accuracy()
    assert len(report["summary"]) == 1
    metrics = report["summary"][0]["metrics"]
    assert metrics["samples"] == 1

    assert len(report["details"]) == 1
    detail = report["details"][0]
    assert detail["target_date"] == "2026-12-25"
    assert detail["actual_high"] > 0
    assert detail["actual_low"] > 0
    # 命中标志必须是布尔
    assert isinstance(detail["high_hit"], bool)
    assert isinstance(detail["low_hit"], bool)


def test_backfill_skips_already_filled(service):
    target = date(2026, 12, 25)
    evaluator = Evaluator(service)
    # 第二次回填，应跳过已回填的
    result = evaluator.backfill()
    assert result["filled"] == 0
    assert result["skipped"] >= 1


def test_accuracy_filter_by_symbol(service):
    evaluator = Evaluator(service)
    report = evaluator.accuracy(symbol="600519")
    assert len(report["summary"]) == 1
    assert report["summary"][0]["symbol"] == "600519"


def test_accuracy_filter_by_market(service):
    evaluator = Evaluator(service)
    report = evaluator.accuracy(market=Market.CN)
    assert len(report["summary"]) == 1
    assert report["summary"][0]["market"] == "CN"
    # 尚无美股预测，过滤 US 应返回空
    assert len(evaluator.accuracy(market=Market.US)["summary"]) == 0


def test_accuracy_metrics_field_complete(service):
    evaluator = Evaluator(service)
    report = evaluator.accuracy()
    m = report["summary"][0]["metrics"]
    for key in (
        "samples",
        "high_coverage",
        "low_coverage",
        "high_mape",
        "low_mape",
        "direction_accuracy",
        "brier_score",
        "strategy_return",
        "benchmark_return",
    ):
        assert key in m


def test_same_day_stages_counted_once(service):
    """同一天三个阶段只算一条样本，且以阶段最晚的那条为准。"""
    target = date(2026, 12, 24)
    symbol_cfg = service.settings.find_symbol("600519")
    as_of = service.provider_for(symbol_cfg.market).calendar.previous_trade_date(target)
    for stage in (Stage.OVERNIGHT, Stage.REFRESH, Stage.CALIBRATED):
        service.predict(symbol_cfg, target, stage, as_of=as_of, persist=True)

    Evaluator(service).backfill()
    report = Evaluator(service).accuracy(symbol="600519")

    metrics = report["summary"][0]["metrics"]
    assert metrics["samples"] == 2  # 12-24 与 12-25 各一条
    day_details = [d for d in report["details"] if d["target_date"] == "2026-12-24"]
    assert len(day_details) == 1
    assert day_details[0]["stage"] == "calibrated"