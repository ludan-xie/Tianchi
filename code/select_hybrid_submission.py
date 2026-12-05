"""Compare independent target choices and export a September trial submission."""

import numpy as np
import pandas as pd

from backtest_balance_redemption import load_daily
from fund_flow_model import ROOT, aggregate_users, forecast, reconcile


OUTPUT = ROOT / "Results" / "hybrid_selection"
SUBMISSION = ROOT / "Submissions" / "v6_申购人均中位数_固定余额赎回.csv"
MEDIAN = ROOT / "Results" / "median_per_user" / "逐日对照.csv"
BALANCE = ROOT / "Results" / "balance_redemption" / "逐日对照.csv"
SEPTEMBER_V1 = ROOT / "Results" / "level_trend_weekday" / "9月模型对照_分.csv"
MODELS = ("v1", "申购中位数", "固定余额赎回", "申购中位数+固定余额赎回",
          "申购中位数+递推余额赎回")
CHOSEN = "申购中位数+固定余额赎回"


def evaluate(rows, scope):
    result = []
    for model in MODELS:
        purchase_error = 100 * (rows[f"{model}申购"] / rows["实际申购"] - 1).abs()
        redeem_error = 100 * (rows[f"{model}赎回"] / rows["实际赎回"] - 1).abs()
        result.append({"范围": scope, "模型": model, "天数": len(rows),
                       "申购MAPE_pct": purchase_error.mean(),
                       "赎回MAPE_pct": redeem_error.mean(),
                       "加权MAPE_pct": .45 * purchase_error.mean() + .55 * redeem_error.mean(),
                       "申购超过30_pct天数": int((purchase_error > 30).sum()),
                       "赎回超过30_pct天数": int((redeem_error > 30).sum())})
    return result


def historical_comparison():
    left = pd.read_csv(MEDIAN, parse_dates=["日期", "预测起点"])
    right = pd.read_csv(BALANCE, parse_dates=["日期", "预测起点"])
    keys = ["日期", "预测起点"]
    if len(left) != len(right) or len(left) != 388:
        raise ValueError("Historical comparison coverage mismatch")
    columns = keys + ["固定起点余额赎回", "递推预测余额赎回", "实际申购", "实际赎回"]
    joined = left.merge(right[columns], on=keys, validate="one_to_one", suffixes=("", "_余额"))
    if len(joined) != 388 or not joined["日期"].is_unique:
        raise ValueError("Historical join mismatch")
    for target in ("申购", "赎回"):
        if not (joined[f"实际{target}"] == joined[f"实际{target}_余额"]).all():
            raise ValueError(f"Actual {target} differs between sources")
    joined["申购中位数申购"] = joined["申购人均中位数申购"]
    joined["申购中位数赎回"] = joined["v1赎回"]
    joined["固定余额赎回申购"] = joined["v1申购"]
    joined["固定余额赎回赎回"] = joined["固定起点余额赎回"]
    joined[f"{CHOSEN}申购"] = joined["申购人均中位数申购"]
    joined[f"{CHOSEN}赎回"] = joined["固定起点余额赎回"]
    joined["申购中位数+递推余额赎回申购"] = joined["申购人均中位数申购"]
    joined["申购中位数+递推余额赎回赎回"] = joined["递推预测余额赎回"]
    return joined.sort_values("日期")


def september_prediction():
    daily_users = aggregate_users()
    reconcile(daily_users)
    daily_balance, _ = load_daily()
    origin = pd.Timestamp("2014-08-31")
    base = forecast(daily_users.loc[:origin], origin)
    history_dates = pd.date_range(end=origin, periods=28)
    median_purchase = (daily_users.loc[history_dates]
                       .groupby(history_dates.dayofweek).purchase_per_buyer.median())
    purchase = (base.pred_buyers.to_numpy()
                * median_purchase.loc[base.index.dayofweek].to_numpy()
                + base.pred_share_amt.to_numpy())
    previous_balance = daily_balance.tBalance.shift(1).loc[history_dates]
    weekday_rate = (daily_balance.total_redeem_amt.loc[history_dates] / previous_balance)
    weekday_rate = weekday_rate.groupby(history_dates.dayofweek).mean()
    origin_balance = daily_balance.loc[origin, "tBalance"]
    redeem = origin_balance * weekday_rate.loc[base.index.dayofweek].to_numpy()
    reference = pd.read_csv(SEPTEMBER_V1, parse_dates=["日期"])
    if not reference["日期"].equals(pd.Series(base.index)):
        raise ValueError("September date mismatch")
    np.testing.assert_allclose(base.detail_purchase, reference["v1申购"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(base.detail_redeem, reference["v1赎回"], rtol=0, atol=1e-6)
    return pd.DataFrame({"日期": base.index, "v1申购_分": base.detail_purchase.to_numpy(),
                         "v1赎回_分": base.detail_redeem.to_numpy(),
                         "候选申购_分": purchase, "候选赎回_分": redeem,
                         "起点余额_分": origin_balance,
                         "同星期赎回率": weekday_rate.loc[base.index.dayofweek].to_numpy()})


def main():
    comparison = historical_comparison()
    scopes = (("全部唯一日期", comparison),
              ("较早十轮_2013年8月至2014年5月",
               comparison.loc[comparison["预测起点"] < "2014-05-31"]),
              ("最近三轮_2014年6至8月",
               comparison.loc[comparison["预测起点"] >= "2014-05-31"]),
              ("剔除2013年8月",
               comparison.loc[comparison["预测起点"] != "2013-07-31"]))
    summary = pd.DataFrame([item for scope, rows in scopes for item in evaluate(rows, scope)])
    monthly = pd.DataFrame([
        {"预测月份": (origin + pd.Timedelta(days=1)).strftime("%Y-%m"), **item}
        for origin, rows in comparison.groupby("预测起点") for item in evaluate(rows, "")
    ]).drop(columns="范围")
    september = september_prediction()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT / "组合评估汇总.csv", index=False, encoding="utf-8-sig")
    monthly.to_csv(OUTPUT / "组合分月对照.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUTPUT / "组合逐日对照.csv", index=False, encoding="utf-8-sig")
    september.to_csv(OUTPUT / "9月预测对照_分.csv", index=False, encoding="utf-8-sig")
    submission = pd.DataFrame({"report_date": september["日期"].dt.strftime("%Y%m%d"),
                               "purchase": np.rint(september["候选申购_分"]).astype("int64"),
                               "redeem": np.rint(september["候选赎回_分"]).astype("int64")})
    if len(submission) != 30 or not submission["report_date"].equals(
            pd.Series(pd.date_range("2014-09-01", periods=30).strftime("%Y%m%d"))):
        raise ValueError("Submission dates invalid")
    if (submission[["purchase", "redeem"]] <= 0).any().any():
        raise ValueError("Submission amounts invalid")
    submission.to_csv(SUBMISSION, index=False, header=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Submission: {SUBMISSION}, {len(submission)} rows")
    print(submission.head(3).to_string(index=False, header=False))


if __name__ == "__main__":
    main()
