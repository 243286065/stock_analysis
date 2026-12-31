"""自动参数搜索与建议报告。

在历史数据上搜索统计基线的 coverage / band_width，用样本外验证挑出
更稳健的组合，对比当前配置生成建议。**只建议、不自动应用**——是否
改 settings.yaml 仍由人决定，避免把实盘当实验场。

与 scripts/grid_search.py 的区别：那是交互式 CLI 工具，本模块是供
定时任务调用的库，返回结构化结果并落盘 JSON 留档。
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from itertools import product
from pathlib import Path

from ..backtest import Backtester
from ..schemas import BacktestMetrics
from ..service import PredictionService

# 建议调整的最小改善阈值：最优候选的样本外校准误差比当前低超过 1 个
# 百分点才建议改，避免对微小波动频繁报警。
_SUGGEST_MIN_IMPROVEMENT = 0.01


def _aggregate(metrics: list[BacktestMetrics]) -> dict | None:
    """把多只股票的指标按样本数加权平均成一个可排序的数。"""
    total = sum(m.samples for m in metrics)
    if total == 0:
        return None

    def wavg(attr: str) -> float:
        return sum(getattr(m, attr) * m.samples for m in metrics) / total

    return {
        "samples": total,
        "excess_return": wavg("excess_return"),
        "high_coverage": wavg("high_coverage"),
        "low_coverage": wavg("low_coverage"),
        "high_mape": wavg("high_mape"),
        "low_mape": wavg("low_mape"),
        "direction_accuracy": wavg("direction_accuracy"),
        "brier_score": wavg("brier_score"),
    }


def _apply_params(
    service: PredictionService, coverage: float, band_width: float, weight_momentum: float
) -> None:
    p = service.settings.prediction
    p.coverage = coverage
    p.band_width = band_width
    p.baseline_weight_momentum = weight_momentum


def _run_window(
    service: PredictionService,
    symbols,
    start: date,
    end: date,
    model_name: str,
) -> dict | None:
    backtester = Backtester(service)
    results: list[BacktestMetrics] = []
    for cfg in symbols:
        metrics = backtester.run(cfg, start, end, model_name=model_name)
        if metrics.samples > 0:
            results.append(metrics)
    return _aggregate(results)


def _calib_error(agg: dict, coverage: float) -> float:
    return (abs(agg["high_coverage"] - coverage) + abs(agg["low_coverage"] - coverage)) / 2


def _rolling_windows(as_of: date) -> dict:
    """以 as_of 为锚的滚动窗口：训练 6 个月、验证 6 个月（日历日近似）。

    Backtester 内部会按交易日历过滤，这里用日历日只为让窗口随时间滚动。
    """
    return {
        "train_start": as_of - timedelta(days=365),
        "train_end": as_of - timedelta(days=183),
        "test_start": as_of - timedelta(days=182),
        "test_end": as_of - timedelta(days=1),
    }


def run_search(
    service: PredictionService,
    as_of: date | None = None,
    top: int = 3,
) -> dict:
    """搜索 coverage × band_width，样本外验证后给出建议。

    方向旋钮 weight_momentum 固定为当前值：区间宽度（coverage/band_width）
    不参与收益排序（见 metrics.compute_metrics），这里聚焦宽度校准。
    """
    settings = service.settings
    base = settings.prediction
    baseline = (base.coverage, base.band_width, base.baseline_weight_momentum)

    symbols = [c for c in settings.symbols]
    as_of = as_of or date.today()
    windows = _rolling_windows(as_of)

    coverage_grid = [round(base.coverage + d, 2) for d in (-0.05, 0.0, 0.05)]
    band_grid = [0.0, 0.15]
    if base.band_width not in band_grid:
        band_grid.append(round(base.band_width, 3))
    weight_grid = [base.baseline_weight_momentum]
    grid = list(product(coverage_grid, band_grid, weight_grid))

    rows: list[dict] = []
    for cov, band, wm in grid:
        _apply_params(service, cov, band, wm)
        agg = _run_window(
            service, symbols, windows["train_start"], windows["train_end"], "stat-baseline"
        )
        if agg is None:
            continue
        rows.append(
            {
                "coverage": cov,
                "band_width": band,
                "weight_momentum": wm,
                "is_baseline": (cov, band, wm) == baseline,
                "calib_error": _calib_error(agg, cov),
                **agg,
            }
        )

    try:
        if not rows:
            return _empty_result(baseline, windows)

        rows.sort(key=lambda r: r["calib_error"])

        # 样本外验证：取训练排名 top_k，并确保当前配置始终参与对比
        candidates = rows[:top]
        baseline_row = next((r for r in rows if r["is_baseline"]), None)
        if baseline_row and baseline_row not in candidates:
            candidates.append(baseline_row)

        verified: list[dict] = []
        for r in candidates:
            _apply_params(service, r["coverage"], r["band_width"], r["weight_momentum"])
            agg = _run_window(
                service, symbols, windows["test_start"], windows["test_end"], "stat-baseline"
            )
            if agg is None:
                continue
            verified.append(
                {**r, "test": {**agg, "calib_error": _calib_error(agg, r["coverage"])}}
            )

        verified.sort(key=lambda r: r["test"]["calib_error"])
        best = verified[0] if verified else None
        baseline_verified = next((r for r in verified if r["is_baseline"]), None)

        suggestion = _make_suggestion(best, baseline_verified)

        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "objective": "calibration",
            "baseline": {
                "coverage": baseline[0],
                "band_width": baseline[1],
                "weight_momentum": baseline[2],
            },
            "symbols_count": len(symbols),
            "windows": {
                "train_start": windows["train_start"].isoformat(),
                "train_end": windows["train_end"].isoformat(),
                "test_start": windows["test_start"].isoformat(),
                "test_end": windows["test_end"].isoformat(),
            },
            "train_ranking": rows,
            "verified": verified,
            "suggestion": suggestion,
        }
    finally:
        # 恢复基线参数，避免污染调用方后续使用
        _apply_params(service, *baseline)


def _empty_result(baseline: tuple, windows: dict) -> dict:
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "objective": "calibration",
        "baseline": {
            "coverage": baseline[0],
            "band_width": baseline[1],
            "weight_momentum": baseline[2],
        },
        "symbols_count": 0,
        "windows": {
            "train_start": windows["train_start"].isoformat(),
            "train_end": windows["train_end"].isoformat(),
            "test_start": windows["test_start"].isoformat(),
            "test_end": windows["test_end"].isoformat(),
        },
        "train_ranking": [],
        "verified": [],
        "suggestion": {
            "action": "skip",
            "message": "训练区间没有得到任何样本，跳过本次搜索。",
        },
    }


def _make_suggestion(best: dict | None, baseline: dict | None) -> dict:
    if best is None:
        return {"action": "skip", "message": "样本外验证无结果，跳过。"}
    if baseline is None:
        return {"action": "skip", "message": "当前配置未进入样本外验证，跳过。"}

    improvement = baseline["test"]["calib_error"] - best["test"]["calib_error"]
    if best["is_baseline"]:
        return {
            "action": "keep",
            "message": "当前配置在样本外仍是最优，无需调整。",
            "best_test_calib_error": best["test"]["calib_error"],
            "baseline_test_calib_error": baseline["test"]["calib_error"],
        }
    if improvement >= _SUGGEST_MIN_IMPROVEMENT:
        return {
            "action": "change",
            "best_coverage": best["coverage"],
            "best_band_width": best["band_width"],
            "message": (
                f"建议将 coverage 从 {baseline['coverage']} 调到 {best['coverage']}、"
                f"band_width 从 {baseline['band_width']} 调到 {best['band_width']}"
                f"（样本外校准误差 {baseline['test']['calib_error']:.1%} → "
                f"{best['test']['calib_error']:.1%}）。"
            ),
            "best_test_calib_error": best["test"]["calib_error"],
            "baseline_test_calib_error": baseline["test"]["calib_error"],
        }
    return {
        "action": "keep",
        "message": (
            f"存在更优候选但改善幅度不足以覆盖过拟合风险"
            f"（当前 {baseline['test']['calib_error']:.1%} vs 最优 "
            f"{best['test']['calib_error']:.1%}），建议保持现状。"
        ),
        "best_test_calib_error": best["test"]["calib_error"],
        "baseline_test_calib_error": baseline["test"]["calib_error"],
    }


def _snapshot_dir(service: PredictionService) -> Path:
    return service.settings.resolve(service.settings.report.output_dir) / "param_search"


def save_snapshot(service: PredictionService, result: dict) -> Path:
    d = _snapshot_dir(service)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{date.today().isoformat()}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def render_suggestion(service: PredictionService, result: dict) -> str:
    b = result["baseline"]
    lines = [
        f"=== 参数搜索建议 {result['generated_at'][:10]} ===",
        f"基线配置：coverage={b['coverage']}  band_width={b['band_width']}  "
        f"weight_momentum={b['weight_momentum']}",
        f"窗口：训练 {result['windows']['train_start']}~{result['windows']['train_end']}  "
        f"验证 {result['windows']['test_start']}~{result['windows']['test_end']}",
        "",
    ]
    if result["train_ranking"]:
        lines.append("训练排名（校准误差升序，* = 当前）：")
        lines.append(
            f"{'coverage':>8} {'band':>6} {'样本':>6} {'高覆盖':>8} {'低覆盖':>8} {'校准误差':>8}"
        )
        for r in result["train_ranking"]:
            flag = " *" if r["is_baseline"] else ""
            lines.append(
                f"{r['coverage']:>8.2f} {r['band_width']:>6.2f} {r['samples']:>6} "
                f"{r['high_coverage']:>8.1%} {r['low_coverage']:>8.1%} "
                f"{r['calib_error']:>8.1%}{flag}"
            )
        lines.append("")
    if result["verified"]:
        lines.append("样本外验证（校准误差升序，* = 当前）：")
        lines.append(
            f"{'coverage':>8} {'band':>6} {'训练误差':>8} {'验证误差':>8} {'验证低覆盖':>10}"
        )
        for r in result["verified"]:
            flag = " *" if r["is_baseline"] else ""
            lines.append(
                f"{r['coverage']:>8.2f} {r['band_width']:>6.2f} "
                f"{r['calib_error']:>8.1%} {r['test']['calib_error']:>8.1%} "
                f"{r['test']['low_coverage']:>10.1%}{flag}"
            )
        lines.append("")
    lines.append(f"结论：{result['suggestion']['message']}")
    return "\n".join(lines) + "\n"
