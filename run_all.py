"""전처리 → 학습 → 검증 → 테스트 예측 → 오류·피크 분석 → 그림 → 요약을 한 번에 실행한다.

    python run_all.py

결과는 outputs/ 아래에 다시 생성된다. 난수 시드는 42로 고정되어 같은 환경에서 같은 결과가 나온다.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data import DEFAULT_DATA, column_profile, daily_frame, load_grid  # noqa: E402
from evaluation import (MODEL_NAMES, daily_scores, error_by_condition, peak_conditions,  # noqa: E402
                        peak_error_cases, peak_threshold, score_table)
from forecast import make_forecast, resolve_interval  # noqa: E402
from forecasters import (final_forecast, fit_load_levels, projected_power_state, stable_week,  # noqa: E402
                         target_hours, weekly_baseline)
from ml_model import ResidualLightGBM  # noqa: E402

OUT = ROOT / "outputs"
# (이름, 목표일 시작, 목표일 끝(미포함), 학습 종료) — 각 기간은 그 이전 자료로만 학습한다.
PERIODS = [
    ("validation_june", "2021-06-01", "2021-07-01", "2021-05-31 23:00"),
    ("validation_july", "2021-07-01", "2021-08-01", "2021-06-30 23:00"),
    ("test", "2021-08-01", "2021-09-15", "2021-07-31 23:00"),
]
FINAL_FORECAST_DATE = "2021-09-15"


def day_ahead_predictions(grid: pd.DataFrame, start: str, end: str, cutoff: pd.Timestamp,
                          lgbm: ResidualLightGBM) -> tuple[pd.DataFrame, list[str]]:
    """목표일마다 전날 23시를 원점으로 00~23시를 예측한다. 실제값 24시간이 모두 있는 날만 평가한다."""
    frames, skipped = [], []
    for day in pd.date_range(start, end, freq="D", inclusive="left"):
        origin = day - pd.Timedelta(hours=1)
        actual = grid["power"].reindex(target_hours(origin))
        if pd.isna(grid["power"].get(origin)) or actual.isna().any():
            skipped.append(str(day.date()))
            continue
        projected = projected_power_state(grid, origin, cutoff)
        final, info = final_forecast(grid, origin, cutoff)
        frames.append(pd.DataFrame({
            "origin_timestamp": origin, "target_timestamp": target_hours(origin), "horizon_hours": np.arange(1, 25),
            "actual": actual.to_numpy(), "actual_production": grid["production"].reindex(target_hours(origin)).to_numpy(),
            "baseline_last_week": weekly_baseline(grid, origin),
            "lightgbm_residual": lgbm.predict(grid, origin),
            "projected_power_state": projected,
            "projected_stable_week": stable_week(grid, origin, projected)[0],
            "final_model": final,
            "stable_week_applied": info["stable_week_applied"],
            "recent_error_applied": bool(info["recent_error_reference_dates"]),
        }))
    return pd.concat(frames, ignore_index=True), skipped


def figures(grid, test, scores, conditions, threshold):
    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.plot(test.target_timestamp, test.actual, color="#222", lw=1, label="Actual")
    ax.plot(test.target_timestamp, test.final_model, color="#d1495b", lw=1, label="Final model")
    ax.plot(test.target_timestamp, test.baseline_last_week, color="#999", lw=.8, ls="--", label="Baseline (last week)")
    ax.axhline(threshold, color="#edae49", lw=1, ls=":", label=f"Peak threshold {threshold:.0f}")
    ax.set(title="Test period: day-ahead forecast (origin = previous day 23:00)", ylabel="Hourly mean power")
    ax.legend(loc="upper right", ncol=4)
    fig.tight_layout()
    fig.savefig(fig_dir / "test_forecast.png", dpi=130)
    plt.close(fig)

    pivot = scores.pivot(index="model", columns="period", values="mae").loc[list(MODEL_NAMES)]
    fig, ax = plt.subplots(figsize=(9, 4))
    pivot[["validation_june_july", "test"]].plot.barh(ax=ax, color=["#66a182", "#d1495b"])
    ax.set(title="Day-ahead MAE by model (lower is better)", xlabel="MAE", ylabel="")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png", dpi=130)
    plt.close(fig)

    err = (test.final_model - test.actual).abs().groupby(test.target_timestamp.dt.hour).mean()
    rate = conditions.query("condition == 'hour'").assign(h=lambda d: d.value.astype(int)).sort_values("h")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(err.index, err.values, color="#00798c")
    axes[0].set(title="Final model test MAE by hour", xlabel="Hour", ylabel="MAE")
    axes[1].bar(rate.h, rate.peak_rate * 100, color="#edae49")
    axes[1].set(title="Training-period peak-hour rate by hour", xlabel="Hour", ylabel="% hours >= threshold")
    fig.tight_layout()
    fig.savefig(fig_dir / "error_and_peak_by_hour.png", dpi=130)
    plt.close(fig)


def md(frame: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(frame.columns)
    fmt = lambda v: "" if pd.isna(v) else (floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    started = time.time()
    for sub in ["predictions", "reports", "models", "figures"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # 1. 전처리·데이터 진단
    grid, diagnostics = load_grid(DEFAULT_DATA)
    daily = daily_frame(grid)
    (OUT / "reports" / "data_diagnostics.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    column_profile(grid).to_csv(OUT / "reports" / "data_column_profile.csv", index=False, encoding="utf-8-sig")
    print(f"[1/5] 데이터: 원본 {diagnostics['rows_raw']}행, 시간 오류 제외 {diagnostics['invalid_time_rows']}행, "
          f"정리 후 결측 시각 {diagnostics['missing_hour_slots_after_cleaning']}개")

    # 2~3. 기간별 학습 및 예측 (검증: 6·7월, 테스트: 8/1~9/14)
    scores, predictions, parameters = [], {}, {}
    for name, start, end, cutoff in PERIODS:
        cutoff = pd.Timestamp(cutoff)
        lgbm = ResidualLightGBM(cutoff).fit(grid)
        frame, skipped = day_ahead_predictions(grid, start, end, cutoff, lgbm)
        threshold = peak_threshold(grid, cutoff)
        predictions[name] = frame
        scores.append(score_table(frame, name, threshold))
        parameters[name] = dict(fit_cutoff=str(cutoff), target_days=[start, end], skipped_incomplete_days=skipped,
                                peak_threshold=threshold, load_levels=fit_load_levels(grid.loc[:cutoff, "power"].dropna()),
                                lightgbm_training_rows=lgbm.training_rows)
        if name == "test":
            joblib.dump(lgbm.model, OUT / "models" / "lightgbm_residual_fit_20210731.joblib")
        print(f"[2/5] {name}: 학습종료 {cutoff}, 평가 {frame.target_timestamp.dt.normalize().nunique()}일, 제외 {skipped}")
    validation = pd.concat([predictions["validation_june"], predictions["validation_july"]], ignore_index=True)
    # 6·7월 합산은 각 행이 자기 기간의 기준값을 쓰도록 날짜별로 다시 묶는다.
    combined = []
    for model in MODEL_NAMES:
        rows = pd.concat([s.loc[s.model.eq(model)] for s in scores[:2]])
        err = validation[model] - validation.actual
        day = validation.target_timestamp.dt.normalize()
        d = pd.DataFrame({"a": validation.actual, "p": validation[model]}).groupby(day).max()
        tp, fp, fn = rows.tp.sum(), rows.fp.sum(), rows.fn.sum()
        combined.append(dict(period="validation_june_july", model=model, description=MODEL_NAMES[model],
                             days=int(rows.days.sum()), hours=int(rows.hours.sum()), mae=float(err.abs().mean()),
                             rmse=float(np.sqrt((err ** 2).mean())), daily_peak_mae=float((d.p - d.a).abs().mean()),
                             peak_threshold=np.nan, peak_days=int(rows.peak_days.sum()), tp=tp, fp=fp, fn=fn,
                             precision=tp / (tp + fp) if tp + fp else np.nan, recall=tp / (tp + fn) if tp + fn else np.nan,
                             f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan))
    scores = pd.concat(scores + [pd.DataFrame(combined)], ignore_index=True)
    scores.to_csv(OUT / "reports" / "model_comparison.csv", index=False, encoding="utf-8-sig")
    (OUT / "models" / "fitted_parameters.json").write_text(json.dumps(parameters, ensure_ascii=False, indent=2), encoding="utf-8")

    best = scores.query("period == 'validation_june_july'").sort_values("mae").iloc[0].model
    print(f"[3/5] 검증기간(6~7월) MAE 최저 모델: {best}")

    validation.to_csv(OUT / "predictions" / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    test = predictions["test"]
    test.to_csv(OUT / "predictions" / "test_predictions_all_models.csv", index=False, encoding="utf-8-sig")
    test[["origin_timestamp", "target_timestamp", "horizon_hours", "actual", "final_model"]].rename(
        columns={"final_model": "predicted_power"}).to_csv(
        OUT / "predictions" / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # 4. 오류·피크 분석 (테스트 기간, 최종모델)
    test_cutoff = pd.Timestamp(PERIODS[-1][3])
    threshold = parameters["test"]["peak_threshold"]
    days = daily_scores(test, threshold)
    days.to_csv(OUT / "reports" / "test_daily_scores.csv", index=False, encoding="utf-8-sig")
    conditions_err = error_by_condition(test, daily)
    conditions_err.to_csv(OUT / "reports" / "test_error_by_condition.csv", index=False, encoding="utf-8-sig")
    cases = peak_error_cases(days, daily)
    cases.to_csv(OUT / "reports" / "test_peak_alert_errors.csv", index=False, encoding="utf-8-sig")
    conditions_peak = peak_conditions(grid, test_cutoff, threshold)
    conditions_peak.to_csv(OUT / "reports" / "train_peak_conditions.csv", index=False, encoding="utf-8-sig")
    figures(grid, test, scores, conditions_peak, threshold)
    print(f"[4/5] 피크 기준 {threshold:.1f} (1~7월 시간 전력 95백분위), FN {int(cases['type'].eq('FN').sum())}일, "
          f"FP {int(cases['type'].eq('FP').sum())}일")

    # 5. 관측 마지막 시각 이후 실제 미래 예측 (2021-09-15 00~23시)
    origin, start, end = resolve_interval(grid, date=FINAL_FORECAST_DATE)
    future, future_summary = make_forecast(grid, origin, start, end, test_cutoff)
    future.to_csv(OUT / "predictions" / f"forecast_{FINAL_FORECAST_DATE}.csv", index=False, encoding="utf-8-sig")
    (OUT / "predictions" / f"forecast_{FINAL_FORECAST_DATE}_summary.json").write_text(
        json.dumps(future_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    write_summary(diagnostics, scores, conditions_err, cases, conditions_peak, future_summary, parameters, time.time() - started)
    print(f"[5/5] {FINAL_FORECAST_DATE} 예측 피크 {future_summary['predicted_peak']:.1f} "
          f"@ {future_summary['predicted_peak_timestamp']} — 전체 {time.time() - started:.0f}초, 결과: outputs/")


def write_summary(diag, scores, cond, cases, peak, future, parameters, seconds):
    cols = ["model", "days", "mae", "rmse", "daily_peak_mae", "tp", "fp", "fn", "f1"]
    table = lambda period: md(scores.query("period == @period")[cols].assign(
        model=lambda d: d.model.map(MODEL_NAMES)))
    state = cond.query("condition == 'day_state'")[["value", "hours", "mae", "share_of_total_abs_error"]]
    inter = peak.query("condition == 'daytime_x_production'")[["value", "hours", "peak_hours", "peak_rate", "mean_power"]]
    text = f"""# 실행 결과 요약 (자동 생성)

- 데이터: `{diag['source_file']}` (SHA-256 `{diag['source_sha256'][:16]}…`), {diag['period'][0]} ~ {diag['period'][1]}
- 원본 {diag['rows_raw']}행 중 시간 값 오류 {diag['invalid_time_rows']}행({', '.join(diag['invalid_time_rows_by_date'])}) 제외, 정리 후 결측 시각 {diag['missing_hour_slots_after_cleaning']}개
- 과제 설정: 매일 **전날 23시까지의 관측**으로 **다음날 00~23시 시간별 평균 전력**을 예측 (목표일의 생산량·날씨는 입력하지 않음)
- 실행 시간 {seconds:.0f}초

## 검증 (6·7월, 각 월 직전까지의 자료로 학습)

{table('validation_june_july')}

## 테스트 (2021-08-01 ~ 09-14, 7월 31일까지 자료로 학습)

{table('test')}

피크 경보: 일 최대 시간전력이 {parameters['test']['peak_threshold']:.1f}(1~7월 95백분위) 이상인 날을 피크일로 정의하고, 예측 일최대가 같은 기준 이상이면 경보.

## 최종모델 테스트 오차: 전날→목표일 가동 상태별 (사후 진단)

{md(state)}

## 피크 경보 오류 사례 (최종모델)

{md(cases) if len(cases) else '없음'}

## 학습기간 피크 발생 조건: 시간대 × 생산 여부

{md(inter)}

## {future['interval_start'][:10]} 예측 (원점 {future['origin_timestamp']})

- 예측 최대 {future['predicted_peak']:.1f} @ {future['predicted_peak_timestamp']}, 점검 권장 시각 {', '.join(t[11:16] for t in future['peak_review_hours'])}
- 피크 경보: {'예' if future['peak_alert'] else '아니오'} (기준 {future['peak_threshold_train_q95']:.1f})
"""
    (OUT / "reports" / "summary.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
