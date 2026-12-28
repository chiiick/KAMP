"""평가지표, 피크 경보, 오류·영향조건 분석."""
from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_NAMES = {
    "baseline_last_week": "베이스라인: 지난주 같은 시각 반복",
    "lightgbm_residual": "LightGBM: 지난주 대비 잔차 학습",
    "projected_power_state": "수학적 상태 투영식",
    "projected_stable_week": "상태 투영 + 안정 가동일 지난주 패턴",
    "final_model": "최종: 상태 투영 + 안정주간 + 최근오차 보정",
}
PEAK_QUANTILE = 0.95


def peak_threshold(grid: pd.DataFrame, cutoff: pd.Timestamp) -> float:
    """학습 종료 시각까지 시간 평균 전력의 95백분위 = 피크 사건 기준."""
    return float(grid.loc[:cutoff, "power"].dropna().quantile(PEAK_QUANTILE))


def alert_scores(actual_peak: pd.Series, predicted_peak: pd.Series, threshold: float) -> dict:
    event, alert = actual_peak.ge(threshold), predicted_peak.ge(threshold)
    tp, fp, fn = int((event & alert).sum()), int((~event & alert).sum()), int((event & ~alert).sum())
    return dict(peak_days=int(event.sum()), tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else np.nan,
                recall=tp / (tp + fn) if tp + fn else np.nan,
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan)


def score_table(frame: pd.DataFrame, period: str, threshold: float) -> pd.DataFrame:
    rows = []
    day = frame.target_timestamp.dt.normalize()
    for model in MODEL_NAMES:
        err = frame[model] - frame.actual
        daily = pd.DataFrame({"actual": frame.actual, "pred": frame[model]}).groupby(day).max()
        rows.append(dict(period=period, model=model, description=MODEL_NAMES[model],
                         days=int(day.nunique()), hours=len(frame),
                         mae=float(err.abs().mean()), rmse=float(np.sqrt((err ** 2).mean())),
                         daily_peak_mae=float((daily.pred - daily.actual).abs().mean()),
                         peak_threshold=threshold, **alert_scores(daily.actual, daily.pred, threshold)))
    return pd.DataFrame(rows)


def day_states(daily: pd.DataFrame) -> pd.Series:
    """전날·목표일 가동 여부 조합 (목표일 생산량은 사후 진단용, 예측 입력 아님)."""
    active = daily.production_sum.gt(0)
    prev = active.shift(1, fill_value=False)  # daily 인덱스는 빠짐없는 연속 날짜
    labels = np.select([prev & active, ~prev & active, prev & ~active],
                       ["연속 가동", "재가동(전날 휴지)", "휴지 시작(전날 가동)"], "연속 휴지")
    return pd.Series(labels, index=daily.index)


def error_by_condition(test: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    frame = test.copy()
    frame["abs_error"] = (frame.final_model - frame.actual).abs()
    frame["day"] = frame.target_timestamp.dt.normalize()
    states = day_states(daily)
    frame["day_state"] = frame.day.map(states)
    frame["hour"] = frame.target_timestamp.dt.hour
    frame["weekday"] = frame.target_timestamp.dt.day_name()
    frame["hour_band"] = pd.cut(frame.hour, [-1, 6, 17, 23], labels=["00-06", "07-17", "18-23"]).astype(str)
    frame["production_now"] = np.where(frame.actual_production.gt(0), "생산>0", "생산=0")
    tables = []
    for col in ["day_state", "weekday", "hour_band", "production_now", "hour"]:
        t = frame.groupby(col).agg(hours=("abs_error", "size"), mae=("abs_error", "mean"),
                                   share_of_total_abs_error=("abs_error", "sum")).reset_index()
        t["share_of_total_abs_error"] /= frame.abs_error.sum()
        t.insert(0, "condition", col)
        tables.append(t.rename(columns={col: "value"}).astype({"value": str}))
    return pd.concat(tables, ignore_index=True)


def daily_scores(test: pd.DataFrame, threshold: float) -> pd.DataFrame:
    day = test.target_timestamp.dt.normalize()
    out = test.groupby(day).agg(actual_peak=("actual", "max"), final_peak=("final_model", "max"),
                                baseline_peak=("baseline_last_week", "max"))
    for model in MODEL_NAMES:
        out[f"mae_{model}"] = (test[model] - test.actual).abs().groupby(day).mean()
    out["actual_peak_hour"] = test.loc[test.groupby(day).actual.idxmax(), "target_timestamp"].dt.hour.to_numpy()
    out["final_peak_hour"] = test.loc[test.groupby(day).final_model.idxmax(), "target_timestamp"].dt.hour.to_numpy()
    out["peak_event"] = out.actual_peak.ge(threshold)
    out["peak_alert"] = out.final_peak.ge(threshold)
    out["alert_result"] = np.select([out.peak_event & out.peak_alert, ~out.peak_event & out.peak_alert,
                                     out.peak_event & ~out.peak_alert], ["TP", "FP", "FN"], "TN")
    return out.rename_axis("date").reset_index()


def peak_error_cases(days: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """FN·FP 날짜와 관측 조건. 전날까지 연속 휴지일 수는 예측 시점에 알 수 있다."""
    states = day_states(daily)
    rows = []
    for _, r in days.loc[days.alert_result.isin(["FN", "FP"])].iterrows():
        d = r.date
        off, cursor = 0, d - pd.Timedelta(days=1)
        while cursor in daily.index and daily.at[cursor, "hours"] == 24 and daily.at[cursor, "production_sum"] == 0:
            off, cursor = off + 1, cursor - pd.Timedelta(days=1)
        rows.append(dict(date=d.date().isoformat(), type=r.alert_result, weekday=d.day_name(),
                         day_state=states.get(d), prior_off_days=off,
                         prior_day_production=daily.production_sum.get(d - pd.Timedelta(days=1)),
                         target_production=daily.production_sum.get(d),
                         actual_peak=r.actual_peak, predicted_peak=r.final_peak,
                         actual_peak_hour=r.actual_peak_hour, predicted_peak_hour=r.final_peak_hour))
    return pd.DataFrame(rows)


def peak_conditions(grid: pd.DataFrame, cutoff: pd.Timestamp, threshold: float) -> pd.DataFrame:
    """학습기간(≤cutoff) 시간별 피크 빈도: 시간대 × 생산 여부, 요일, 시각, 기온 구간."""
    f = grid.loc[:cutoff, ["power", "production", "temperature"]].dropna(subset=["power"]).copy()
    f["peak"] = f.power.ge(threshold)
    f["daytime_08_17"] = np.where(f.index.hour.isin(range(8, 18)), "08-17시", "그 외")
    f["production_active"] = np.where(f.production.gt(0), "생산>0", "생산=0")
    f["daytime_x_production"] = f.daytime_08_17 + " / " + f.production_active
    f["weekday"] = f.index.day_name()
    f["hour"] = f.index.hour.astype(str)
    f["temperature_band"] = pd.cut(f.temperature, [-50, 0, 10, 20, 25, 30, 50]).astype(str)
    f["production_band"] = pd.cut(f.production, [-1, 0, 50, 100, 200, 1e9],
                                  labels=["0", "1-50", "51-100", "101-200", ">200"]).astype(str)
    tables = []
    for col in ["daytime_x_production", "weekday", "hour", "temperature_band", "production_band"]:
        t = f.groupby(col).agg(hours=("peak", "size"), peak_hours=("peak", "sum"), peak_rate=("peak", "mean"),
                               mean_power=("power", "mean")).reset_index()
        t.insert(0, "condition", col)
        tables.append(t.rename(columns={col: "value"}))
    return pd.concat(tables, ignore_index=True)
