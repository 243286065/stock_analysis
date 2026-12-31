"""调度任务：三个时点、两个市场的每日预测。

一个目标交易日会经历三个阶段：
  overnight  : 收盘后生成初版
  refresh    : 开盘前用最新数据刷新
  calibrated : 集合竞价/盘前数据校准后的最终版

美股没有集合竞价，calibrated 用盘前最新成交价兜底。
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from ..report import export, render_terminal
from ..schemas import MARKET_TIMEZONES, Market, Stage
from ..service import PredictionService


def _now(market: Market) -> datetime:
    return datetime.now(ZoneInfo(MARKET_TIMEZONES[market]))


def resolve_target(service: PredictionService, market: Market, stage: Stage):
    """返回 (target_date, as_of)。

    overnight 用当天收盘数据预测下一个交易日；refresh/calibrated 预测
    今天（若今天是交易日），数据取到今天。
    """
    today = _now(market).date()
    calendar = service.provider_for(market).calendar
    if stage is Stage.OVERNIGHT:
        return calendar.next_trade_date(today), today
    target = today if calendar.is_trade_date(today) else calendar.next_trade_date(today)
    return target, target


def run_stage(service: PredictionService, market: Market, stage: Stage) -> list:
    """执行某个市场某个阶段的全股票池预测并输出报告。

    失败时落运行日志而不上抛，避免单次数据源抖动中断整个调度。
    """
    try:
        target, as_of = resolve_target(service, market, stage)
        predictions = service.predict_pool(
            target,
            stage,
            market=market,
            model_name=service.registry.active_name,
        )
        if predictions:
            print(render_terminal(predictions))
            export(
                predictions,
                service.settings.resolve(service.settings.report.output_dir),
                service.settings.report.formats,
                prefix=f"{market.value}_{stage.value}",
            )
        return predictions
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        service.store.log_run("job_error", f"{market.value}-{stage.value}: {msg}")
        print(f"[{market.value}-{stage.value}] 预测失败：{msg}")
        return []


def run_backfill(service: PredictionService, market: Market) -> dict:
    """收盘后回填已到期预测的实际值，并评估准确率。

    在 overnight 之后运行，此时目标日实际高低点已可从数据源拉取。
    """
    from ..evaluate import Evaluator

    try:
        evaluator = Evaluator(service)
        result = evaluator.backfill(market=market)
        report = evaluator.accuracy(market=market)

        print(
            f"[{market.value} 收盘回填] 新增 {result['filled']}，"
            f"已存在 {result['skipped']}，待数据 {result['pending']}"
        )
        service.store.log_run(
            "backfill",
            f"{market.value} filled={result['filled']} skipped={result['skipped']} pending={result['pending']}",
        )
        if not report["summary"]:
            print("  暂无已回填预测，准确率暂不可评估。")
            return report

        for item in report["summary"]:
            m = item["metrics"]
            print(
                f"  {item['symbol']:<10} 样本={m['samples']} "
                f"高点覆盖={m['high_coverage']:.1%} 低点覆盖={m['low_coverage']:.1%} "
                f"高MAPE={m['high_mape']:.2%} 方向={m['direction_accuracy']:.1%} "
                f"Brier={m['brier_score']:.3f}"
            )
        return report
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        service.store.log_run("job_error", f"{market.value}-backfill: {msg}")
        print(f"[{market.value}-backfill] 回填失败：{msg}")
        return {}


def run_weekly_report(service: PredictionService) -> None:
    """汇总本周已回填预测的准确率，对比上次快照并留档。"""
    from ..report.weekly import build_report, render, save_snapshot

    try:
        report = build_report(service)
        text = render(service, report)
        path = save_snapshot(service, report)
        print(text)
        print(f"评估报告已写入 {path}")
        service.store.log_run("weekly_report", f"symbols={len(report['summary'])}")
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        service.store.log_run("job_error", f"weekly_report: {msg}")
        print(f"[weekly_report] 失败：{msg}")


def run_param_search(service: PredictionService) -> None:
    """自动搜索统计基线参数，可选自动应用并生成建议报告。"""
    from ..report.param_search import render_suggestion, run_search, save_snapshot

    try:
        result = run_search(service)
        suggestion = result["suggestion"]
        applied = False
        if suggestion["action"] == "change" and service.settings.prediction.auto_apply:
            from ..optimize import apply_params

            apply_params(
                service,
                suggestion["best_coverage"],
                suggestion["best_band_width"],
                reason=suggestion["message"],
            )
            applied = True

        text = render_suggestion(service, result)
        path = save_snapshot(service, result)
        print(text)
        if applied:
            print("已按 auto_apply=true 自动应用上述参数（可用 param rollback 回退）。")
        else:
            print(f"参数搜索建议已写入 {path}")
        status = "applied" if applied else suggestion["action"]
        service.store.log_run("param_search", status)
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        service.store.log_run("job_error", f"param_search: {msg}")
        print(f"[param_search] 失败：{msg}")


def register_jobs(scheduler, service: PredictionService) -> None:
    """把每个市场三个时点的任务注册到调度器上。

    misfire_grace_time 放宽到 1 小时：机器休眠或重启导致的错过不会被静默丢弃；
    coalesce 保证堆积的多次 misfire 只补跑一次；max_instances=1 防止任务叠跑。
    """
    from apscheduler.triggers.cron import CronTrigger

    job_kwargs = dict(
        misfire_grace_time=3600, coalesce=True, max_instances=1, replace_existing=True
    )

    table = {
        Market.CN: {
            Stage.OVERNIGHT: dict(hour=15, minute=35, timezone=MARKET_TIMEZONES[Market.CN]),
            Stage.REFRESH: dict(hour=8, minute=45, timezone=MARKET_TIMEZONES[Market.CN]),
            Stage.CALIBRATED: dict(hour=9, minute=26, timezone=MARKET_TIMEZONES[Market.CN]),
        },
        Market.US: {
            Stage.OVERNIGHT: dict(hour=16, minute=35, timezone=MARKET_TIMEZONES[Market.US]),
            Stage.REFRESH: dict(hour=8, minute=45, timezone=MARKET_TIMEZONES[Market.US]),
            Stage.CALIBRATED: dict(hour=9, minute=26, timezone=MARKET_TIMEZONES[Market.US]),
        },
    }

    for market in service.settings.schedule.markets:
        for stage, trigger_kwargs in table[market].items():
            scheduler.add_job(
                run_stage,
                CronTrigger(day_of_week="mon-fri", **trigger_kwargs),
                args=[service, market, stage],
                id=f"{market.value}-{stage.value}",
                name=f"{market.value} {stage.value}",
                **job_kwargs,
            )

    # 收盘后回填 + 评估：紧跟 overnight 之后，此时当日实际高低点已落数据源
    backfill_table = {
        Market.CN: dict(hour=15, minute=45, timezone=MARKET_TIMEZONES[Market.CN]),
        Market.US: dict(hour=16, minute=45, timezone=MARKET_TIMEZONES[Market.US]),
    }
    for market in service.settings.schedule.markets:
        scheduler.add_job(
            run_backfill,
            CronTrigger(day_of_week="mon-fri", **backfill_table[market]),
            args=[service, market],
            id=f"{market.value}-backfill",
            name=f"{market.value} backfill",
            **job_kwargs,
        )

    # 每周评估报告：周一早间汇总本周准确率并留档趋势（见 report/weekly.py）
    scheduler.add_job(
        run_weekly_report,
        CronTrigger(
            day_of_week="mon", hour=7, minute=0, timezone=MARKET_TIMEZONES[Market.CN]
        ),
        args=[service],
        id="weekly-report",
        name="weekly accuracy report",
        **job_kwargs,
    )

    # 每周参数搜索建议：周一早间在历史数据上搜索参数并给出建议（见 report/param_search.py）
    scheduler.add_job(
        run_param_search,
        CronTrigger(
            day_of_week="mon", hour=7, minute=30, timezone=MARKET_TIMEZONES[Market.CN]
        ),
        args=[service],
        id="param-search",
        name="weekly param search",
        **job_kwargs,
    )