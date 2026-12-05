"""Compare fixed 90/153/240-day RF training windows on identical month-end folds."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

import compare_direct_random_forest as rf
from diagnose_rf_holiday_factors import set_historical_calendar
from evaluate_rf_score_proxy import points
from fund_flow_model import ROOT, TOTALS, aggregate_users, reconcile


OUTPUT = ROOT / "Results" / "rf_training_windows"
V1_HISTORY = ROOT / "Results" / "level_trend_weekday" / "逐日回测.csv"
CURRENT_HISTORY = ROOT / "Results" / "direct_random_forest" / "逐日回测.csv"
V1_SEPTEMBER = ROOT / "Results" / "level_trend_weekday" / "9月模型对照_分.csv"
SCORED_V9 = ROOT / "Submissions" / "v9_仅原始随机森林申购_119.2319.csv"
SCORED_V10 = ROOT / "Submissions" / "v10_仅原始随机森林赎回_115.9905.csv"
WINDOWS = (90, 153, 240)
ORIGINS = pd.date_range("2014-02-28", "2014-07-31", freq="ME")
FINAL_ORIGIN = pd.Timestamp("2014-08-31")


def forecast_one(daily, origin, days):
    origin = pd.Timestamp(origin)
    train_dates = pd.date_range(end=origin, periods=days)
    training = daily.loc[train_dates]
    if len(training) != days or not training.index.equals(train_dates):
        raise ValueError(f"Missing {days}-day training history at {origin}")
    future = pd.date_range(origin + pd.Timedelta(days=1), periods=30)
    result = pd.DataFrame({"日期": future, "预测起点": origin})
    for label, target, mode in (("申购", TOTALS[0], "absolute"),
                                ("赎回", TOTALS[1], "directional")):
        x_train, x_future = rf.features(train_dates, mode), rf.features(future, mode)
        if list(x_train.columns) != list(x_future.columns):
            raise ValueError("Feature columns differ")
        forest = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                       max_features=.8, random_state=2026, n_jobs=-1)
        forest.fit(x_train, training[target])
        result[f"RF{days}{label}"] = np.maximum(forest.predict(x_future), 0)
    return result


def score(rows, purchase, redeem, name, scope):
    p = (rows[purchase] / rows["实际申购"] - 1).abs()
    r = (rows[redeem] / rows["实际赎回"] - 1).abs()
    return {"范围": scope, "模型": name, "天数": len(rows),
            "申购MAPE_pct": 100*p.mean(), "赎回MAPE_pct": 100*r.mean(),
            "加权MAPE_pct": 100*(.45*p.mean()+.55*r.mean()),
            "申购误差超过30_pct天数": int((p>.3).sum()),
            "赎回误差超过30_pct天数": int((r>.3).sum()),
            "零到30线性代理_30天": 300*(.45*points(p,"零到30线性").mean()
                                        +.55*points(r,"零到30线性").mean()),
            "10到30线性代理_30天": 300*(.45*points(p,"10到30线性").mean()
                                        +.55*points(r,"10到30线性").mean()),
            "10到30平方代理_30天": 300*(.45*points(p,"10到30平方").mean()
                                        +.55*points(r,"10到30平方").mean()),
            "10到30平方根代理_30天": 300*(.45*points(p,"10到30平方根").mean()
                                          +.55*points(r,"10到30平方根").mean())}


def evaluate(rows, scope):
    result = [score(rows,"v1申购","v1赎回","v1",scope)]
    if "现行RF申购" in rows and rows["现行RF申购"].notna().all():
        result.append(score(rows,"现行RF申购","v1赎回","现行v9",scope))
    for days in WINDOWS:
        result.append(score(rows,f"RF{days}申购","v1赎回",f"RF{days}申购+v1赎回",scope))
        result.append(score(rows,f"RF{days}申购",f"RF{days}赎回",f"RF{days}双侧",scope))
    return result


def validate_final(september):
    scored9 = pd.read_csv(SCORED_V9, header=None, names=["date","purchase","redeem"])
    scored10 = pd.read_csv(SCORED_V10, header=None, names=["date","purchase","redeem"])
    dates = september["日期"].dt.strftime("%Y%m%d").astype("int64")
    if not dates.equals(scored9.date) or not dates.equals(scored10.date):
        raise ValueError("Scored September dates do not match")
    if not np.rint(september["RF153申购"]).astype("int64").equals(scored9.purchase):
        raise ValueError("153-day purchase differs from scored v9")
    if not np.rint(september["RF153赎回"]).astype("int64").equals(scored10.redeem):
        raise ValueError("153-day redemption differs from scored v10")


def main():
    set_historical_calendar()
    daily = aggregate_users()
    reconcile(daily)
    saved_v1 = pd.read_csv(V1_HISTORY, parse_dates=["日期","预测起点"])
    frames = []
    for origin in ORIGINS:
        pieces = [forecast_one(daily, origin, days) for days in WINDOWS]
        frame = pieces[0]
        for piece in pieces[1:]:
            frame = frame.merge(piece, on=["日期","预测起点"], validate="one_to_one")
        baseline = saved_v1.loc[saved_v1["预测起点"] == origin,
                                ["日期","预测起点","v1申购","v1赎回","实际申购","实际赎回"]]
        frame = frame.merge(baseline, on=["日期","预测起点"], validate="one_to_one")
        if len(frame) != 30:
            raise ValueError(f"Incomplete comparison at {origin}")
        for label, target in (("申购",TOTALS[0]), ("赎回",TOTALS[1])):
            np.testing.assert_array_equal(frame[f"实际{label}"], daily.loc[frame["日期"],target])
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    current = pd.read_csv(CURRENT_HISTORY,parse_dates=["日期","预测起点"])
    current = current[["日期","预测起点","随机森林申购","随机森林赎回"]].rename(
        columns={"随机森林申购":"现行RF申购","随机森林赎回":"现行RF赎回"})
    panel = panel.merge(current,on=["日期","预测起点"],how="left",validate="one_to_one")
    panel["预测月份"] = (panel["预测起点"]+pd.Timedelta(days=1)).dt.strftime("%Y-%m")
    scopes = (("共同六轮_2014年3至8月",panel),
              ("选型五轮_2014年3至7月",panel.loc[panel["预测月份"]!="2014-08"]),
              ("8月单轮检查",panel.loc[panel["预测月份"]=="2014-08"]),
              ("与现行v9可比_2014年5至8月",panel.loc[panel["预测月份"]>="2014-05"]))
    summary = pd.DataFrame([item for name, part in scopes for item in evaluate(part,name)])
    monthly = pd.DataFrame([item for month, part in panel.groupby("预测月份",sort=True)
                            for item in evaluate(part,month)])
    september = forecast_one(daily,FINAL_ORIGIN,WINDOWS[0])
    for days in WINDOWS[1:]:
        september = september.merge(forecast_one(daily,FINAL_ORIGIN,days),
                                    on=["日期","预测起点"],validate="one_to_one")
    v1_sep = pd.read_csv(V1_SEPTEMBER,parse_dates=["日期"])
    september = september.merge(v1_sep[["日期","v1申购","v1赎回"]],on="日期",validate="one_to_one")
    validate_final(september)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for name,table in (("逐日回测",panel),("汇总",summary),("分月对照",monthly),
                       ("9月窗口预测对照_分",september)):
        table.to_csv(OUTPUT/f"{name}.csv",index=False,encoding="utf-8-sig")
    print(summary[["范围","模型","天数","申购MAPE_pct","赎回MAPE_pct","加权MAPE_pct",
                   "申购误差超过30_pct天数","赎回误差超过30_pct天数","10到30线性代理_30天"]]
          .to_string(index=False,float_format=lambda x:f"{x:.2f}"))
    print("153-day September predictions match scored v9 and v10")


if __name__ == "__main__":
    main()
