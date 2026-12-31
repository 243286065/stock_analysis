"""自动参数搜索建议的测试。全部用 mock 数据，离线。"""

from __future__ import annotations

import pytest

from stock_analysis.config import load_settings
from stock_analysis.report.param_search import render_suggestion, run_search, save_snapshot
from stock_analysis.service import PredictionService


@pytest.fixture(scope="module")
def service(tmp_path_factory) -> PredictionService:
    settings = load_settings()
    settings.data.provider = "mock"
    settings.database.path = str(tmp_path_factory.mktemp("param_search") / "ps.db")
    settings.report.output_dir = str(tmp_path_factory.mktemp("reports"))
    return PredictionService.from_settings(settings)


def test_run_search_returns_suggestion(service):
    pred = service.settings.prediction
    baseline = (pred.coverage, pred.band_width, pred.baseline_weight_momentum)

    result = run_search(service)

    assert result["baseline"]["coverage"] == baseline[0]
    assert result["baseline"]["band_width"] == baseline[1]
    assert result["suggestion"]["action"] in {"keep", "change", "skip"}
    # mock 能合成历史数据，训练排名与样本外验证应非空
    assert result["train_ranking"]
    assert result["verified"]
    # 跑完后参数已恢复，未被污染
    assert pred.coverage == baseline[0]
    assert pred.band_width == baseline[1]
    assert pred.baseline_weight_momentum == baseline[2]


def test_render_and_save(service):
    result = run_search(service)
    text = render_suggestion(service, result)
    assert "基线配置" in text
    assert "结论" in text

    path = save_snapshot(service, result)
    assert path.exists()
