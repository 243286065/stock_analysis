"""预测结果的展示与导出。

终端渲染用于快速查看，JSON 导出用于留档和外部消费。
后续可扩展飞书、邮件等推送通道。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from ..schemas import STAGE_LABELS, Prediction


def _buy_signal(up_probability: float) -> str:
    if up_probability >= 0.65:
        return "买入"
    if up_probability >= 0.55:
        return "关注"
    if up_probability <= 0.35:
        return "回避"
    if up_probability <= 0.45:
        return "偏弱"
    return "观望"


def render_terminal(predictions: list[Prediction]) -> str:
    if not predictions:
        return "没有预测结果。\n"

    header = (
        f"{'代码':<10} {'市场':<4} {'目标日':<12} {'阶段':<10} "
        f"{'高点':>10} {'低点':>10} {'上涨概率':>8} {'建议仓位':>8} {'信号':<6}"
    )
    lines = [header, "-" * len(header)]
    for pred in predictions:
        high = pred.range.high.point
        low = pred.range.low.point
        lines.append(
            f"{pred.symbol:<10} {str(pred.market):<4} {pred.target_date.isoformat():<12} "
            f"{STAGE_LABELS[pred.stage]:<10} {high:>10.2f} {low:>10.2f} "
            f"{pred.up_probability:>8.1%} {pred.position.ratio:>8.0%} "
            f"{_buy_signal(pred.up_probability):<6}"
        )
    return "\n".join(lines) + "\n"


def render_detail(prediction: Prediction) -> str:
    band = prediction.range
    return "\n".join(
        [
            f"{prediction.symbol}（{prediction.market}）目标日 {prediction.target_date.isoformat()} "
            f"[{STAGE_LABELS[prediction.stage]}]",
            f"  最高价：点估计 {band.high.point:.2f}，区间 [{band.high.low:.2f}, {band.high.high:.2f}]",
            f"  最低价：点估计 {band.low.point:.2f}，区间 [{band.low.low:.2f}, {band.low.high:.2f}]",
            f"  上涨概率：{prediction.up_probability:.1%}  建议仓位：{prediction.position.ratio:.0%}",
            f"  信号：{_buy_signal(prediction.up_probability)}",
            f"  模型：{prediction.model.provider}/{prediction.model.name} "
            f"(config={prediction.model.config_hash})"
            + ("（命中缓存）" if prediction.from_cache else ""),
            f"  依据：{prediction.reason}",
        ]
    )


def write_json(predictions: list[Prediction], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [pred.model_dump(mode="json") for pred in predictions]
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def export(
    predictions: list[Prediction],
    output_dir: Path,
    formats: list[str],
    prefix: str = "prediction",
) -> list[Path]:
    """按配置的格式写出报告，返回生成的文件路径。"""
    written: list[Path] = []
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if "json" in formats:
        written.append(write_json(predictions, output_dir / f"{prefix}_{stamp}.json"))
    return written