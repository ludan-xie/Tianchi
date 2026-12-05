"""Backtest redemption as known balance times a recent weekday redemption rate."""

from pathlib import Path

import numpy as np
import pandas as pd

from fund_flow_model import ROOT, SOURCE


BASELINE = ROOT / "Results" / "level_trend_weekday" / "逐日回测.csv"
OUTPUT = ROOT / "Results" / "balance_redemption"
MODELS = ("v1", "固定起点余额", "递推预测余额")


def load_daily():
    cols = ["report_date", "tBalance", "total_purchase_amt", "total_redeem_amt"]
    daily = pd.read_csv(SOURCE, usecols=cols, dtype="int64").groupby("report_date").sum()
    daily.index = pd.to_datetime(daily.index.astype(str), format="%Y%m%d")
    daily.index.name = "日期"
    if not daily.index.equals(pd.date_range("2013-07-01", "2014-08-31")):
        raise ValueError("Incomplete daily source")
    # Transaction accounting confirms that tBalance is an end-of-day balance.
    gap = (daily.tBalance.diff()
           - (daily.total_purchase_amt - daily.total_redeem_amt)).iloc[1:]
    if gap.abs().max() > 100 or gap.ne(0).sum() > 1:
        raise ValueError("Balance does not reconcile to flows")
    return daily, gap


def evaluate(rows, scope):
    result = []
    purchase_error = 100 * (rows["v1申购"] / rows["实际申购"] - 1).abs()
    for model in MODELS:
        redeem_error = 100 * (rows[f"{model}赎回"] / rows["实际赎回"] - 1).abs()
        result.append({"范围": scope, "模型": model, "天数": len(rows),
                       "申购MAPE_pct": purchase_error.mean(),
                       "赎回MAPE_pct": redeem_error.mean(),
                       "加权MAPE_pct": .45 * purchase_error.mean() + .55 * redeem_error.mean(),
                       "赎回误差不超过10_pct天数": int((redeem_error <= 10).sum()),
                       "赎回误差超过30_pct天数": int((redeem_error > 30).sum())})
    return result


def main():
    daily, gap = load_daily()
    panel = pd.read_csv(BASELINE, parse_dates=["日期", "预测起点"])
    if (panel[["v1申购", "v1赎回", "实际申购", "实际赎回"]] <= 0).any().any():
        raise ValueError("Positive forecasts and actuals required")
    frames, rates = [], []
    for origin, rows in panel.groupby("预测起点", sort=True):
        rows = rows.sort_values("日期").copy()
        history_dates = pd.date_range(end=origin, periods=28)
        history = daily.loc[history_dates]
        # The denominator for each known redemption is the prior day's balance.
        prior_balance = daily.tBalance.shift(1).loc[history_dates]
        if prior_balance.isna().any() or (prior_balance <= 0).any():
            raise ValueError(f"Unavailable balance history at {origin}")
        history_rate = history.total_redeem_amt / prior_balance
        weekday_rate = history_rate.groupby(history_dates.dayofweek).mean()
        opening_balance = float(daily.loc[origin, "tBalance"])
        projected_balance = opening_balance
        for idx, row in rows.iterrows():
            rate = float(weekday_rate.loc[row["日期"].dayofweek])
            fixed_redeem = opening_balance * rate
            dynamic_redeem = projected_balance * rate
            rows.loc[idx, "固定起点余额赎回"] = fixed_redeem
            rows.loc[idx, "递推预测余额赎回"] = dynamic_redeem
            rows.loc[idx, "预测当日初余额"] = projected_balance
            rows.loc[idx, "起点余额"] = opening_balance
            rows.loc[idx, "历史同星期赎回率"] = rate
            projected_balance += row["v1申购"] - dynamic_redeem
            if projected_balance <= 0:
                raise ValueError(f"Projected negative balance at {row['日期']}")
        frames.append(rows)
        for weekday, rate in weekday_rate.items():
            rates.append({"预测起点": origin, "星期": weekday + 1,
                          "起点余额_分": opening_balance, "近4周平均赎回率": rate,
                          "第30天推算期末余额_分": projected_balance})
    comparison = pd.concat(frames, ignore_index=True)
    comparison = (comparison.sort_values(["日期", "预测起点"])
                  .drop_duplicates("日期", keep="last").sort_values("日期"))
    if len(comparison) != 388:
        raise ValueError("Unexpected evaluation coverage")
    summary = pd.DataFrame([
        item for scope, rows in (("全部唯一日期", comparison),
                                 ("最近三轮_2014年6至8月", comparison.loc[comparison["预测起点"] >= "2014-05-31"]))
        for item in evaluate(rows, scope)
    ])
    monthly = pd.DataFrame([
        {"预测月份": (origin + pd.Timedelta(days=1)).strftime("%Y-%m"), **item}
        for origin, rows in comparison.groupby("预测起点")
        for item in evaluate(rows, "")
    ]).drop(columns="范围")
    first_month = comparison.loc[comparison["预测起点"] == comparison["预测起点"].min()]
    later = comparison.drop(first_month.index)
    sensitivity = pd.DataFrame([
        item for item in evaluate(later, "剔除2013年8月")
    ])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("逐日对照", comparison), ("汇总", summary),
                        ("分月对照", monthly), ("各期赎回率", pd.DataFrame(rates)),
                        ("剔除首月敏感性", sensitivity)):
        table.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"Balance check: {len(gap)} transitions, {gap.ne(0).sum()} nonzero, max gap {gap.abs().max():.0f} fen")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(monthly.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(sensitivity.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
