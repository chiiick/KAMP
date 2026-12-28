"""지정 날짜·시간구간 전력 예측 (최종모델).

예)
  python forecast.py --date 2021-09-15
  python forecast.py --start "2021-09-15 08:00" --end "2021-09-15 12:00"
  python forecast.py --date 2021-08-20 --origin "2021-08-19 23:00"   # 과거 날짜 재현

예측 원점은 기본적으로 구간 시작 직전의 마지막 관측 시각이며, 구간은 원점에서 1~24시간 이내여야 한다.
최종모델의 보정 단계(안정주간·최근오차)는 전날 23시 원점에서 적용되고, 그 외 원점에서는 상태 투영식만 쓴다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data import DEFAULT_DATA, load_grid  # noqa: E402
from evaluation import peak_threshold  # noqa: E402
from forecasters import final_forecast, restart_profile, target_hours  # noqa: E402

FIT_CUTOFF = "2021-07-31 23:00"


def make_forecast(grid: pd.DataFrame, origin: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp,
                  fit_cutoff: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    cutoff = min(origin, fit_cutoff)
    values, info = final_forecast(grid, origin, cutoff)
    frame = pd.DataFrame({"origin_timestamp": origin, "target_timestamp": target_hours(origin),
                          "horizon_hours": np.arange(1, 25), "predicted_power": values})
    frame = frame.loc[frame.target_timestamp.ge(start) & frame.target_timestamp.lt(end)].reset_index(drop=True)
    if len(frame) != int((end - start) / pd.Timedelta(hours=1)) or not np.isfinite(frame.predicted_power).all():
        raise AssertionError("요청 구간 예측이 불완전합니다")
    threshold = peak_threshold(grid, cutoff)
    peak = frame.loc[frame.predicted_power.idxmax()]
    summary = dict(
        model="projected_power_state + stable_week25 + recent_error",
        origin_timestamp=str(origin), fit_cutoff=str(cutoff),
        interval_start=str(start), interval_end_exclusive=str(end), hours=len(frame),
        predicted_peak_timestamp=str(peak.target_timestamp), predicted_peak=float(peak.predicted_power),
        predicted_mean=float(frame.predicted_power.mean()),
        peak_review_hours=[str(t) for t in frame.nlargest(min(4, len(frame)), "predicted_power").target_timestamp],
        peak_threshold_train_q95=threshold,
        peak_alert=bool(peak.predicted_power >= threshold),
        **info,
    )
    scenario = restart_profile(grid, origin)
    if scenario is not None:
        s = pd.Series(scenario, index=target_hours(origin)).loc[start:end - pd.Timedelta(hours=1)]
        summary["conditional_restart_scenario"] = dict(
            assumption="3일 이상 휴지 후 월요일 재가동을 가정한 참고 시나리오(실제 가동 여부는 미확인)",
            predicted_peak_timestamp=str(s.idxmax()), predicted_peak=float(s.max()),
            peak_alert=bool(s.max() >= threshold), hourly=[round(float(v), 3) for v in s])
    return frame, summary


def resolve_interval(grid, date=None, start=None, end=None, origin=None):
    if date and (start or end):
        raise ValueError("--date와 --start/--end는 함께 쓸 수 없습니다")
    if bool(start) != bool(end):
        raise ValueError("--start와 --end를 함께 지정하세요")
    observed = grid["power"].dropna().index
    if date:
        start = pd.Timestamp(date).normalize()
        end = start + pd.Timedelta(days=1)
    elif start:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
    if origin:
        origin = pd.Timestamp(origin)
    elif start is not None:
        before = observed[observed < start]
        if before.empty:
            raise ValueError("구간 이전에 관측된 원점이 없습니다")
        origin = before.max()
    else:
        origin = observed.max()
    if origin not in observed:
        raise ValueError("예측 원점은 전력이 관측된 정시여야 합니다")
    if start is None:
        start, end = origin + pd.Timedelta(hours=1), origin + pd.Timedelta(hours=25)
    first = (start - origin) / pd.Timedelta(hours=1)
    last = (end - origin) / pd.Timedelta(hours=1) - 1
    if start != start.floor("h") or end <= start or first < 1 or last > 24:
        raise ValueError("구간은 예측 원점 이후 1~24시간 이내의 정시 구간이어야 합니다 (--end 미포함)")
    return origin, start, end


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--date")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--origin")
    p.add_argument("--fit-cutoff", default=FIT_CUTOFF)
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "predictions" / "forecast.csv")
    a = p.parse_args()
    grid, _ = load_grid(a.data)
    origin, start, end = resolve_interval(grid, a.date, a.start, a.end, a.origin)
    frame, summary = make_forecast(grid, origin, start, end, pd.Timestamp(a.fit_cutoff))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.output, index=False, encoding="utf-8-sig")
    a.output.with_name(a.output.stem + "_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(json.dumps({k: v for k, v in summary.items() if k != "conditional_restart_scenario"},
                     ensure_ascii=False, indent=2))
    print("저장:", a.output)


if __name__ == "__main__":
    main()
