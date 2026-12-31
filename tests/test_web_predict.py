"""Web「触发预测」的阶段目标日解析测试。

验证 _do_predict 与调度口径一致：overnight 预测下一交易日，
refresh/calibrated 预测当天（若当天是交易日），而不是无脑取第二天。
"""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from stock_analysis.config import load_settings
from stock_analysis.service import PredictionService
from stock_analysis.webapp import _Handler


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> PredictionService:
    settings = load_settings()
    settings.data.provider = "mock"
    settings.database.path = str(tmp_path_factory.mktemp("webpred") / "webpred.db")
    return PredictionService.from_settings(settings)


class _StubHandler(_Handler):
    """只提供 _do_predict 所需的 service 属性，跳过 socket 初始化。"""

    def __init__(self, service: PredictionService):
        self.service = service


@pytest.fixture
def frozen_today(monkeypatch):
    """把「今天」冻结为 2026-12-25（周五，交易日）。"""
    from stock_analysis.scheduler import jobs

    moment = datetime(2026, 12, 25, 10, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
    monkeypatch.setattr(jobs, "_now", lambda market: moment)
    return date(2026, 12, 25)


def test_stage_specific_targets(service, frozen_today):
    handler = _StubHandler(service)
    preds = handler._do_predict(
        {"symbols": ["600519"], "stages": ["overnight", "refresh"]}, "tester"
    )
    by_stage = {p["stage"]: p for p in preds}

    # overnight 预测下一交易日（12-25 周五 → 12-28 周一）
    assert by_stage["overnight"]["target_date"] == "2026-12-28"
    # refresh 预测当天
    assert by_stage["refresh"]["target_date"] == frozen_today.isoformat()


def test_pool_uses_market_calendar(service, frozen_today):
    handler = _StubHandler(service)
    preds = handler._do_predict(
        {"market": "CN", "stages": ["calibrated"]}, "tester"
    )
    assert preds
    assert all(p["target_date"] == frozen_today.isoformat() for p in preds)