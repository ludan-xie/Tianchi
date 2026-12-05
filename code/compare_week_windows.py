"""Paired four- and eight-week backtests of the ungrouped user-detail model."""
import pandas as pd

from fund_flow_model import ORIGINS, PARTS, ROOT, TOTALS, aggregate_users, forecast, reconcile


OUTPUT = ROOT / "Results" / "four_vs_eight_weeks"
TARGETS = ["申购", "赎回"]


def compare_origin(daily, origin):
    history = daily.loc[:origin]
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=30, name="日期")
    result = daily.loc[dates, TOTALS].copy()
    result.columns = ["实际申购_分", "实际赎回_分"]
    result.insert(0, "预测起点", origin)
    for weeks in [4, 8]:
        f = forecast(history, origin, weeks=weeks)
        for part in PARTS:
            result[f"{weeks}周_{part}"] = f["pred_" + part]
        for target, col in zip(TARGETS, ["detail_purchase", "detail_redeem"]):
            result[f"{weeks}周{target}_分"] = f[col]
            result[f"{weeks}周{target}误差_pct"] = 100 * (f[col] / result[f"实际{target}_分"] - 1).abs()
        result[f"{weeks}周加权误差_pct"] = .45 * result[f"{weeks}周申购误差_pct"] + .55 * result[f"{weeks}周赎回误差_pct"]
    return result.rename_axis("日期")


def metrics(frame):
    row = {"预测数": len(frame)}
    for target in [*TARGETS, "加权"]:
        four = frame[f"4周{target}误差_pct"]
        eight = frame[f"8周{target}误差_pct"]
        row[f"4周{target}MAPE_pct"] = four.mean()
        row[f"8周{target}MAPE_pct"] = eight.mean()
        row[f"8周{target}改善_百分点"] = (four - eight).mean()
        row[f"8周{target}更准次数"] = (eight < four).sum()
    return row


def main():
    daily = aggregate_users()
    reconcile(daily)
    earliest = daily.index.min() + pd.Timedelta(days=55)
    origins = pd.date_range(earliest, ORIGINS[-1], freq=pd.offsets.MonthEnd())
    comparison = pd.concat([compare_origin(daily, o) for o in origins])
    if comparison.isna().any().any():
        raise ValueError("Incomplete paired forecasts")
    by_origin = comparison.groupby("预测起点")
    periods = {(o + pd.Timedelta(days=1)).strftime("%Y-%m"): metrics(rows)
               for o, rows in by_origin}
    origin = comparison["预测起点"]
    periods["2014年6–7月验证"] = metrics(comparison[origin.between(ORIGINS[0], ORIGINS[1])])
    periods["2014年6–8月"] = metrics(comparison[origin >= ORIGINS[0]])
    periods["更早共同窗口"] = metrics(comparison[origin < ORIGINS[0]])
    periods["全部共同窗口"] = metrics(comparison)
    summary = pd.DataFrame.from_records(list(periods.values()), index=list(periods)).rename_axis("预测期间")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT / "逐日预测.csv", encoding="utf-8-sig")
    summary.to_csv(OUTPUT / "误差对照.csv", encoding="utf-8-sig")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
