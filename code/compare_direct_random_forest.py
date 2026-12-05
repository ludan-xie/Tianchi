"""Calendar random forests on daily totals, compared with the v1 user-detail model.

The feature sets and forest parameters reproduce the selected *unmodified* models
described in the supplied run_experiment.py. All historical forecasts use only
outcomes available at their own month-end origin.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from fund_flow_model import ROOT, TOTALS, aggregate_users, reconcile


OUTPUT = ROOT / "Results" / "direct_random_forest"
V1_HISTORY = ROOT / "Results" / "level_trend_weekday" / "逐日回测.csv"
V1_SEPTEMBER = ROOT / "Results" / "level_trend_weekday" / "9月模型对照_分.csv"
START = pd.Timestamp("2014-04-01")
ORIGINS = pd.to_datetime(["2014-04-30", "2014-05-31", "2014-06-30", "2014-07-31"])
FINAL_ORIGIN = pd.Timestamp("2014-08-31")
MAKEUP_DATES = pd.to_datetime(["2014-01-26", "2014-02-08", "2014-05-04", "2014-09-28", "2014-10-11"])
HOLIDAY_DATES = pd.to_datetime([
    "2014-01-01", "2014-01-31", "2014-02-01", "2014-02-02", "2014-02-03",
    "2014-02-04", "2014-02-05", "2014-02-06", "2014-04-05", "2014-04-06",
    "2014-04-07", "2014-05-01", "2014-05-02", "2014-05-03", "2014-05-31",
    "2014-06-01", "2014-06-02", "2014-09-06", "2014-09-07", "2014-09-08",
    "2014-10-01", "2014-10-02", "2014-10-03", "2014-10-04", "2014-10-05",
    "2014-10-06", "2014-10-07",
])


def holiday_blocks():
    days = sorted(HOLIDAY_DATES.normalize().unique())
    blocks = []
    start = end = days[0]
    for day in days[1:]:
        if (day - end).days > 1:
            blocks.append((start, end))
            start = day
        end = day
    blocks.append((start, end))
    return blocks


def features(dates, holiday_mode):
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    values = pd.DataFrame(index=range(len(dates)))
    for day in range(7):
        values[f"weekday_{day}"] = (dates.weekday == day).astype(float)
    for day in range(1, 32):
        values[f"day_{day}"] = (dates.day == day).astype(float)
    for month in range(1, 13):
        values[f"month_{month}"] = (dates.month == month).astype(float)
    for week in range(5):
        values[f"weekofmonth_{week}"] = (((dates.day - 1) // 7) == week).astype(float)
    makeup = np.isin(dates.normalize(), MAKEUP_DATES)
    values["is_weekend"] = ((dates.weekday >= 5) & ~makeup).astype(float)
    values["is_makeup_workday"] = makeup.astype(float)
    values["day_sin"] = np.sin(2 * np.pi * dates.day / 31)
    values["day_cos"] = np.cos(2 * np.pi * dates.day / 31)
    values["is_holiday"] = dates.normalize().isin(HOLIDAY_DATES).astype(float)
    if holiday_mode == "absolute":
        values["holiday_distance"] = [min(10, min(abs((date - h).days) for h in HOLIDAY_DATES))
                                      for date in dates]
    elif holiday_mode == "directional":
        to_next, since_previous = [], []
        blocks = holiday_blocks()
        for date in dates:
            date = date.normalize()
            if any(start <= date <= end for start, end in blocks):
                to_next.append(0)
                since_previous.append(0)
            else:
                next_starts = [start for start, _ in blocks if start > date]
                previous_ends = [end for _, end in blocks if end < date]
                to_next.append(min(10, (next_starts[0] - date).days) if next_starts else 10)
                since_previous.append(min(10, (date - previous_ends[-1]).days)
                                      if previous_ends else 10)
        values["days_to_next_holiday_start"] = to_next
        values["days_since_previous_holiday_end"] = since_previous
    else:
        raise ValueError(holiday_mode)
    return values.astype(float)


def predict_at_origin(daily, origin):
    origin = pd.Timestamp(origin)
    train = daily.loc[START:origin]
    future_dates = pd.date_range(origin + pd.Timedelta(days=1), periods=30)
    if len(train) < 30 or not train.index.max() < future_dates.min():
        raise ValueError("Training/future boundary invalid")
    result = pd.DataFrame({"日期": future_dates, "预测起点": origin})
    for label, target, mode in (("申购", TOTALS[0], "absolute"),
                                ("赎回", TOTALS[1], "directional")):
        x_train, x_future = features(train.index, mode), features(future_dates, mode)
        if list(x_train.columns) != list(x_future.columns):
            raise ValueError("Feature schema differs across train and forecast")
        forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                       max_features=.8, random_state=2026, n_jobs=-1)
        forest.fit(x_train, train[target])
        result[f"随机森林{label}"] = np.maximum(forest.predict(x_future), 0)
    result["训练天数"] = len(train)
    return result


def metrics(rows, scope):
    records = []
    for model in ("v1", "随机森林"):
        purchase_error = (rows[f"{model}申购"] / rows["实际申购"] - 1).abs() * 100
        redeem_error = (rows[f"{model}赎回"] / rows["实际赎回"] - 1).abs() * 100
        records.append({"范围": scope, "模型": model, "天数": len(rows),
                        "申购MAPE_pct": purchase_error.mean(),
                        "赎回MAPE_pct": redeem_error.mean(),
                        "加权MAPE_pct": .45 * purchase_error.mean() + .55 * redeem_error.mean(),
                        "申购误差超过30_pct天数": int((purchase_error > 30).sum()),
                        "赎回误差超过30_pct天数": int((redeem_error > 30).sum())})
    return records


def main():
    daily = aggregate_users()
    reconcile(daily)
    reference = pd.read_csv(V1_HISTORY, parse_dates=["日期", "预测起点"])
    rounds = []
    for origin in ORIGINS:
        forecast = predict_at_origin(daily, origin)
        saved = reference.loc[reference["预测起点"] == origin,
                              ["日期", "预测起点", "v1申购", "v1赎回", "实际申购", "实际赎回"]]
        compared = forecast.merge(saved, on=["日期", "预测起点"], validate="one_to_one")
        if len(compared) != 30 or not compared["日期"].eq(forecast["日期"]).all():
            raise ValueError(f"v1 comparison does not align at {origin}")
        for label, target in (("申购", TOTALS[0]), ("赎回", TOTALS[1])):
            np.testing.assert_array_equal(compared[f"实际{label}"],
                                          daily.loc[forecast["日期"], target])
        rounds.append(compared)
    panel = pd.concat(rounds, ignore_index=True)
    summary = pd.DataFrame([item for scope, rows in (("四轮合计", panel),
                       ("前三轮_2014年5至7月", panel.loc[panel["预测起点"] < "2014-07-31"]),
                       ("最近一轮_2014年8月", panel.loc[panel["预测起点"] == "2014-07-31"]))
                       for item in metrics(rows, scope)])
    monthly = pd.DataFrame([{"预测月份": (origin + pd.Timedelta(days=1)).strftime("%Y-%m"), **item}
                            for origin, rows in panel.groupby("预测起点")
                            for item in metrics(rows, "")]).drop(columns="范围")
    september = predict_at_origin(daily, FINAL_ORIGIN)
    v1_september = pd.read_csv(V1_SEPTEMBER, parse_dates=["日期"])
    september = september.merge(v1_september[["日期", "v1申购", "v1赎回"]],
                                on="日期", validate="one_to_one")
    if len(september) != 30:
        raise ValueError("September comparison is not 30 days")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("逐日回测", panel), ("回测汇总", summary),
                        ("分月回测", monthly), ("9月预测对照_分", september)):
        table.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(monthly.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(september[["日期", "随机森林申购", "随机森林赎回"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
