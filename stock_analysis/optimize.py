"""统计基线参数的自动应用与回退。

参数搜索（report/param_search.py）找到更优组合后，可据此写回
settings.yaml 并记录变更历史；当新参数被证明更差时，可从历史回退
到上一个值。写回 YAML 只精准修改 prediction 段的 coverage / band_width
两行，避免全量 dump 破坏 symbol 的字符串类型或引入格式噪音。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from .config import PROJECT_ROOT
from .service import PredictionService

SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
HISTORY_PATH = PROJECT_ROOT / "data" / "param_history.json"

_COVERAGE_RE = re.compile(r"(?m)^(\s*coverage:\s*)[^\n]*$")
_BAND_RE = re.compile(r"(?m)^(\s*band_width:\s*)[^\n]*$")


def _load_history() -> dict:
    if not HISTORY_PATH.exists():
        return {"history": []}
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"history": []}
    except (json.JSONDecodeError, OSError):
        return {"history": []}


def _save_history(history: dict) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _patch_yaml(coverage: float, band_width: float) -> None:
    text = SETTINGS_PATH.read_text(encoding="utf-8")
    text = _COVERAGE_RE.sub(lambda m: f"{m.group(1)}{coverage}", text)
    text = _BAND_RE.sub(lambda m: f"{m.group(1)}{band_width}", text)
    SETTINGS_PATH.write_text(text, encoding="utf-8")


def apply_params(
    service: PredictionService,
    coverage: float,
    band_width: float,
    reason: str = "",
) -> dict:
    """应用新参数：写回 settings.yaml、更新内存、追加历史。"""
    pred = service.settings.prediction
    before_cov = pred.coverage
    before_band = pred.band_width
    if before_cov == coverage and before_band == band_width:
        return {"applied": False, "reason": "参数未变化"}

    history = _load_history()
    history.setdefault("history", []).append(
        {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "coverage_before": before_cov,
            "coverage_after": coverage,
            "band_before": before_band,
            "band_after": band_width,
            "reason": reason,
        }
    )
    _patch_yaml(coverage, band_width)
    _save_history(history)
    pred.coverage = coverage
    pred.band_width = band_width
    return {"applied": True, "history_len": len(history["history"])}


def rollback(service: PredictionService) -> dict:
    """回退最近一次参数变更，恢复到变更前的值。"""
    history = _load_history()
    items = history.get("history", [])
    if not items:
        return {"rolled_back": False, "reason": "没有可回退的历史"}
    last = items[-1]
    _patch_yaml(last["coverage_before"], last["band_before"])
    items.pop()
    _save_history(history)
    pred = service.settings.prediction
    pred.coverage = last["coverage_before"]
    pred.band_width = last["band_before"]
    return {
        "rolled_back": True,
        "coverage": last["coverage_before"],
        "band_width": last["band_before"],
        "from_coverage": last["coverage_after"],
        "from_band_width": last["band_after"],
    }


def history() -> list[dict]:
    """返回参数变更历史（最近在前）。"""
    return list(reversed(_load_history().get("history", [])))
