"""每周预测准确率评估报告。

把线上落库的预测与实际值配对，按股票汇总准确性指标，对比上次快照给出
环比变化，并落盘 JSON 留档形成趋势。数据积累由每日回填任务自动完成，
本报告只是定期把累积的样本汇总成人能看的趋势。
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

from ..service import PredictionService


def build_report(service: PredictionService) -> dict:
    """生成当前准确率快照 {generated_at, summary}。"""
    from ..evaluate import Evaluator

    summary = Evaluator(service).accuracy()["summary"]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": summary,
    }


def _snapshot_dir(service: PredictionService) -> Path:
    return service.settings.resolve(service.settings.report.output_dir) / "weekly"


def _latest_snapshot(service: PredictionService) -> dict | None:
    d = _snapshot_dir(service)
    if not d.exists():
        return None
    files = sorted(d.glob("*.json"))
    if not files:
        return None
    try:
        return json.loads(files[-1].read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def save_snapshot(service: PredictionService, report: dict) -> Path:
    d = _snapshot_dir(service)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{date.today().isoformat()}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def render(service: PredictionService, report: dict) -> str:
    """渲染终端报告，并对比上一份快照给出环比变化。"""
    current = {item["symbol"]: item for item in report["summary"]}
    prev_report = _latest_snapshot(service)
    prev = (
        {item["symbol"]: item for item in prev_report.get("summary", [])}
        if prev_report
        else {}
    )

    header = (
        f"{'代码':<10} {'市场':<4} {'样本':>5} {'高覆盖':>8} {'低覆盖':>8} "
        f"{'方向':>6} {'超额':>8}   环比(高/低/方向/超额)"
    )
    lines = [
        f"=== 每周预测准确率评估 {report['generated_at'][:10]} ===",
        header,
        "-" * len(header),
    ]
    for sym, item in sorted(current.items()):
        m = item["metrics"]
        excess = m["strategy_return"] - m["benchmark_return"]
        p = prev.get(sym)
        if p:
            pm = p["metrics"]
            p_excess = pm["strategy_return"] - pm["benchmark_return"]
            delta = (
                m["high_coverage"] - pm["high_coverage"],
                m["low_coverage"] - pm["low_coverage"],
                m["direction_accuracy"] - pm["direction_accuracy"],
                excess - p_excess,
            )
            delta_str = (
                f"{delta[0]:+.1%}/{delta[1]:+.1%}/{delta[2]:+.1%}/{delta[3]:+.1%}"
            )
        else:
            delta_str = "新增"
        lines.append(
            f"{sym:<10} {item['market']:<4} {m['samples']:>5} "
            f"{m['high_coverage']:>8.1%} {m['low_coverage']:>8.1%} "
            f"{m['direction_accuracy']:>6.1%} {excess:>+8.2%}   {delta_str}"
        )
    if not current:
        lines.append("（暂无已回填的预测，无法评估。）")
    return "\n".join(lines) + "\n"
