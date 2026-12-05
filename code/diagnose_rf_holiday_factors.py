"""Test whether RF holiday residual corrections transfer to later holiday blocks."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import compare_direct_random_forest as rf
from diagnose_calendar_events import BREAKS, MAKEUP
from fund_flow_model import ROOT, TOTALS, aggregate_users, reconcile


OUTPUT = ROOT / "Results" / "rf_holiday_factors"
CURRENT_RF_PANEL = ROOT / "Results" / "direct_random_forest" / "逐日回测.csv"
FIRST_DATA = pd.Timestamp("2013-07-01")
ORIGINS = pd.date_range("2013-08-31", "2014-05-31", freq="ME")


def set_historical_calendar():
    # The main v9 module keeps its original 2014 calendar in normal runs.
    # This auxiliary run adds the earlier government-listed breaks and makeup days.
    historical = [day for _, start, end in BREAKS for day in pd.date_range(start, end)]
    rf.HOLIDAY_DATES = pd.DatetimeIndex(sorted(set(rf.HOLIDAY_DATES) | set(historical)))
    rf.MAKEUP_DATES = pd.DatetimeIndex(sorted(set(rf.MAKEUP_DATES) |
                                              {pd.Timestamp(day) for day in MAKEUP}))


def walk_forward(daily):
    output = []
    for origin in ORIGINS:
        # Match the final v9 fit's 153 calendar days (2014-04-01..2014-08-31).
        # The two 2013 origins have shorter history because data begins in July.
        train_start = max(FIRST_DATA, origin - pd.Timedelta(days=152))
        train = daily.loc[train_start:origin]
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=30)
        rows = pd.DataFrame({"日期": dates, "预测起点": origin})
        for label, target, mode in (("申购", TOTALS[0], "absolute"),
                                    ("赎回", TOTALS[1], "directional")):
            model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                          max_features=.8, random_state=2026, n_jobs=-1)
            model.fit(rf.features(train.index, mode), train[target])
            rows[f"RF{label}"] = np.maximum(model.predict(rf.features(dates, mode)), 0)
            rows[f"实际{label}"] = daily.loc[dates, target].to_numpy()
        rows["训练天数"] = len(train)
        output.append(rows)
    return pd.concat(output, ignore_index=True)


def mark_holidays(panel):
    panel = panel.copy()
    panel["假期"] = ""
    panel["假期序号"] = 0
    panel["假期第几天"] = 0
    for number, (name, start, end) in enumerate(BREAKS, 1):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        mask = panel["日期"].between(start, end)
        panel.loc[mask, "假期"] = name
        panel.loc[mask, "假期序号"] = number
        panel.loc[mask, "假期第几天"] = (panel.loc[mask, "日期"] - start).dt.days + 1
    return panel


def estimate(history, label, day, by_day):
    if by_day:
        sample = history.loc[history["假期第几天"].clip(upper=3) == min(day, 3)]
    else:
        sample = history
    if sample.empty:
        return 1.0, 0
    log_ratio = np.log(sample[f"实际{label}"] / sample[f"RF{label}"])
    factor = np.exp(np.median(log_ratio) * len(sample) / (len(sample) + 10))
    return float(np.clip(factor, .85, 1.15)), len(sample)


def apply_factors(panel):
    events = panel.loc[panel["假期"] != ""].copy()
    for label in ("申购", "赎回"):
        events[f"实际预测比_{label}"] = events[f"实际{label}"] / events[f"RF{label}"]
        for method, by_day in (("整体", False), ("分天", True)):
            fitted, counts = [], []
            for _, row in events.iterrows():
                prior = events.loc[events["假期序号"] < row["假期序号"]]
                factor, n = estimate(prior, label, row["假期第几天"], by_day)
                fitted.append(factor)
                counts.append(n)
            events[f"{method}{label}因子"] = fitted
            events[f"{method}{label}样本数"] = counts
            events[f"{method}{label}预测"] = events[f"RF{label}"] * events[f"{method}{label}因子"]
    return events


def score(rows, method):
    errors = {}
    for label in ("申购", "赎回"):
        col = f"RF{label}" if method == "原始RF" else f"{method}{label}预测"
        errors[label] = (rows[col] / rows[f"实际{label}"] - 1).abs()
    p, r = errors["申购"], errors["赎回"]
    proxy = .45 * np.clip((.3-p)/.2, 0, 1) + .55 * np.clip((.3-r)/.2, 0, 1)
    return {"天数": len(rows), "申购MAPE_pct": 100*p.mean(),
            "赎回MAPE_pct": 100*r.mean(),
            "加权MAPE_pct": 100*(.45*p.mean()+.55*r.mean()),
            "申购超过30_pct天数": int((p>.3).sum()),
            "赎回超过30_pct天数": int((r>.3).sum()),
            "线性积分代理_每日期望满分10": float(10*proxy.sum())}


def current_model_analogue():
    """Apply the September leaderboard coefficients to the current RF's five holiday days."""
    panel = pd.read_csv(CURRENT_RF_PANEL, parse_dates=["日期"])
    day_in_break = {}
    for name, start, end in BREAKS:
        if name in ("2014劳动节", "2014端午"):
            first = pd.Timestamp(start)
            for date in pd.date_range(start, end):
                day_in_break[date] = (date - first).days + 1
    rows = panel.loc[panel["日期"].isin(day_in_break)].copy()
    rows["假期第几天"] = rows["日期"].map(day_in_break)
    rows["人工申购因子"] = 1.105
    rows["人工赎回因子"] = rows["假期第几天"].map({1: .97, 2: .88, 3: .85})
    rows["人工申购预测"] = rows["随机森林申购"] * rows["人工申购因子"]
    rows["人工赎回预测"] = rows["随机森林赎回"] * rows["人工赎回因子"]
    rows["RF申购"] = rows["随机森林申购"]
    rows["RF赎回"] = rows["随机森林赎回"]
    summary = pd.DataFrame([{"范围": "现行RF近两次小长假", "方法": method, **score(rows, method)}
                            for method in ("原始RF", "人工")])
    return rows, summary


def main():
    set_historical_calendar()
    daily = aggregate_users()
    reconcile(daily)
    panel = mark_holidays(walk_forward(daily))
    events = apply_factors(panel)
    if events["假期"].nunique() < 5:
        raise ValueError("Too few historical holiday blocks")
    # The first event has no fitting history; evaluate after the first two blocks.
    later = events.loc[events["假期序号"] > 2]
    summary = pd.DataFrame([{"范围": scope, "方法": method, **score(rows, method)}
                            for scope, rows in (("全部可见假期", events),
                                                ("首两段之后", later))
                            for method in ("原始RF", "整体", "分天")])
    per_event = pd.DataFrame([{"假期": name, "方法": method, **score(rows, method)}
                              for name, rows in events.groupby("假期", sort=False)
                              for method in ("原始RF", "整体", "分天")])
    analogue, analogue_summary = current_model_analogue()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, frame in (("扩展逐日回测", panel), ("假期逐日与因子", events),
                        ("假期汇总", summary), ("逐假期对照", per_event),
                        ("现行RF近两次小长假对照", analogue),
                        ("现行RF因子对照汇总", analogue_summary)):
        frame.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"Forecast days: {len(panel)}, holiday days: {len(events)}, blocks: {events['假期'].nunique()}")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(analogue_summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(events[["日期", "假期", "假期第几天", "实际预测比_申购", "实际预测比_赎回",
                  "整体申购因子", "整体赎回因子", "分天申购因子", "分天赎回因子"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
