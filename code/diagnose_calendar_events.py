"""Audit v1 errors on official weekday holidays and weekend workdays."""
import numpy as np
import pandas as pd

from fund_flow_model import ORIGINS, ROOT, aggregate_users, forecast, reconcile


DEST = ROOT / "Results" / "calendar_events"
# Official notices for 2013 and 2014; include the adjoining weekends in each break.
# Entries cover the historical evaluation period and September 2014.
BREAKS = [
    ("2013中秋", "2013-09-19", "2013-09-21"), ("2013国庆", "2013-10-01", "2013-10-07"),
    ("2014元旦", "2014-01-01", "2014-01-01"), ("2014春节", "2014-01-31", "2014-02-06"),
    ("2014清明", "2014-04-05", "2014-04-07"), ("2014劳动节", "2014-05-01", "2014-05-03"),
    ("2014端午", "2014-05-31", "2014-06-02"), ("2014中秋", "2014-09-06", "2014-09-08"),
]
MAKEUP = {"2013-09-22": "2013中秋", "2013-09-29": "2013国庆", "2013-10-12": "2013国庆",
          "2014-01-26": "2014春节", "2014-02-08": "2014春节", "2014-05-04": "2014劳动节",
          "2014-09-28": "2014国庆"}
HOLIDAY, WORKDAY = "工作日放假", "周末调休上班"


def calendar_labels():
    labels = {}
    for name, start, end in BREAKS:
        for dt in pd.date_range(start, end):
            labels[dt] = (name, HOLIDAY if dt.weekday() < 5 else "假期内普通周末")
    for date, name in MAKEUP.items():
        dt = pd.Timestamp(date)
        assert dt.weekday() >= 5 and dt not in labels
        labels[dt] = (name, WORKDAY)
    return labels


def monthly_rows(daily, origin, labels):
    p = forecast(daily.loc[:origin], origin)
    month_dates = pd.date_range(p.index[0], p.index[0] + pd.offsets.MonthEnd(0))
    # The frozen weekday forecast repeats weekly. Only day 31 is supplementary.
    by_weekday = p.iloc[:7].set_axis(p.index[:7].dayofweek)
    p = by_weekday.loc[month_dates.dayofweek].set_axis(month_dates)
    actual = daily.loc[month_dates]
    names = [labels.get(dt, ("", "普通同星期日")) for dt in month_dates]
    result = []
    for target, count, unit, col in [("申购", "buyers", "purchase_per_buyer", "purchase"),
                                     ("赎回", "redeemers", "redeem_per_redeemer", "redeem")]:
        t = pd.DataFrame(names, index=month_dates, columns=["节日", "类型"])
        t["星期"] = month_dates.dayofweek
        t["业务"] = target
        t["预测起点"] = origin
        t["预测_分"] = p["detail_" + col]
        t["实际_分"] = actual["total_" + col + "_amt"]
        t["有向偏差_pct"] = 100 * (t["预测_分"] / t["实际_分"] - 1)
        n, a = p["pred_" + count], actual[count]
        u, b = p["pred_" + unit], actual[unit]
        t["人数贡献_百分点"] = 50 * (n-a) * (u+b) / t["实际_分"]
        t["人均贡献_百分点"] = 50 * (u-b) * (n+a) / t["实际_分"]
        income = p.pred_share_amt - actual.share_amt if target == "申购" else 0
        t["收益贡献_百分点"] = 100 * income / t["实际_分"]
        effects = ["人数贡献_百分点", "人均贡献_百分点", "收益贡献_百分点"]
        np.testing.assert_allclose(t[effects].sum(axis=1), t["有向偏差_pct"], atol=1e-9)
        t["最大绝对贡献"] = t[effects].abs().idxmax(axis=1)
        # Ordinary controls from the same forecast month; always exclude designated breaks.
        controls = t.loc[t["类型"].eq("普通同星期日") & (month_dates.day <= 30)]
        matches = controls.groupby("星期")
        t["普通同星期样本数"] = t["星期"].map(matches.size())
        t["普通同星期平均偏差_pct"] = t["星期"].map(matches["有向偏差_pct"].mean())
        t["实际较普通同星期均值_pct"] = 100 * (t["实际_分"] / t["星期"].map(matches["实际_分"].mean()) - 1)
        result.append(t.loc[t["类型"].isin([HOLIDAY, WORKDAY])])
    return pd.concat(result).rename_axis("日期")


def summarize(g):
    error = g["有向偏差_pct"]
    return {"天数": len(g), "高估天数": error.gt(0).sum(), "低估天数": error.lt(0).sum(),
            "平均偏差_pct": error.mean(), "偏差中位数_pct": error.median(), "MAPE_pct": error.abs().mean(),
            "匹配普通日平均偏差_pct": g["普通同星期平均偏差_pct"].mean(),
            "实际较普通同星期变动中位数_pct": g["实际较普通同星期均值_pct"].median(),
            "人数贡献最大天数": g["最大绝对贡献"].eq("人数贡献_百分点").sum(),
            "人均贡献最大天数": g["最大绝对贡献"].eq("人均贡献_百分点").sum()}


def main():
    daily = aggregate_users()
    reconcile(daily)
    labels = calendar_labels()
    origins = pd.date_range(daily.index.min() + pd.Timedelta(days=27), ORIGINS[-1], freq=pd.offsets.MonthEnd())
    detail = pd.concat([monthly_rows(daily, o, labels) for o in origins]).sort_index()
    detail["评估范围"] = np.where(detail.index.day <= 30, "原回测", "31日补充")
    main_days = detail.loc[detail["评估范围"].eq("原回测")]
    assert main_days["普通同星期样本数"].ge(1).all()
    rows = [{"类型": typ, "业务": business, **summarize(g)}
            for (typ, business), g in main_days.groupby(["类型","业务"])]
    summary = pd.DataFrame(rows)
    DEST.mkdir(parents=True, exist_ok=True)
    detail.to_csv(DEST / "逐事件日.csv", encoding="utf-8-sig")
    summary.to_csv(DEST / "分类汇总.csv", index=False, encoding="utf-8-sig")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
