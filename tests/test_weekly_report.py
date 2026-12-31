"""每周评估报告的测试。全部用 mock 数据，离线。"""

from __future__ import annotations

from datetime import date

import pytest

from stock_analysis.config import load_settings
from stock_analysis.evaluate import Evaluator
from stock_analysis.report.weekly import build_report, render, save_snapshot
from stock_analysis.schemas import Stage
from stock_analysis.service import PredictionService


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> PredictionService:
    settings = load_settings()
    settings.data.provider = "mock"
    settings.database.path = str(tmp_path_factory.mktemp("weekly") / "w.db")
    return PredictionService.from_settings(settings)


def _make_filled(service: PredictionService, target: date):
    cfg = service.settings.find_symbol("600519")
    as_of = service.provider_for(cfg.market).calendar.previous_trade_date(target)
    service.predict(cfg, target, Stage.OVERNIGHT, as_of=as_of, persist=True)
    Evaluator(service).backfill()


def test_weekly_report_flow(service):
    _make_filled(service, date(2026, 12, 24))
    _make_filled(service, date(2026, 12, 25))

    report = build_report(service)
    assert report["summary"], "应有已回填预测的汇总"

    text = render(service, report)
    assert "600519" in text
    assert "每周预测准确率评估" in text

    path = save_snapshot(service, report)
    assert path.exists()

    # 第二次保存后，render 应能对比上次快照，而不是显示「新增」
    report2 = build_report(service)
    text2 = render(service, report2)
    assert "新增" not in text2
