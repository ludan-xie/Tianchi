"""Test four-week weekday medians for per-user amounts, keeping v1 counts."""

import numpy as np
import pandas as pd

from fund_flow_model import ROOT, aggregate_users, forecast, reconcile


SOURCE = ROOT / "Results" / "level_trend_weekday" / "逐日回测.csv"
OUTPUT = ROOT / "Results" / "median_per_user"
MODELS = ("v1", "赎回人均中位数", "申购人均中位数", "两侧人均中位数")


def evaluate(rows, scope):
    result = []
    for model in MODELS:
        purchase = 100 * (rows[f"{model}申购"] / rows["实际申购"] - 1).abs()
        redeem = 100 * (rows[f"{model}赎回"] / rows["实际赎回"] - 1).abs()
        result.append({"范围": scope, "模型": model, "天数": len(rows),
                       "申购MAPE_pct": purchase.mean(), "赎回MAPE_pct": redeem.mean(),
                       "加权MAPE_pct": .45 * purchase.mean() + .55 * redeem.mean(),
                       "申购误差超过30_pct天数": int((purchase > 30).sum()),
                       "赎回误差超过30_pct天数": int((redeem > 30).sum())})
    return result


def main():
    daily = aggregate_users()
    reconcile(daily)
    reference = pd.read_csv(SOURCE, parse_dates=["日期", "预测起点"])
    frames, fitted = [], []
    for origin, reference_rows in reference.groupby("预测起点", sort=True):
        predicted = forecast(daily.loc[:origin], origin)
        rows = reference_rows.sort_values("日期").copy()
        if not rows["日期"].reset_index(drop=True).equals(pd.Series(predicted.index)):
            raise ValueError(f"Prediction date mismatch at {origin}")
        np.testing.assert_allclose(predicted.detail_purchase, rows["v1申购"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(predicted.detail_redeem, rows["v1赎回"], rtol=0, atol=1e-6)
        history_dates = pd.date_range(end=origin, periods=28)
        history = daily.loc[history_dates]
        medians = history.groupby(history_dates.dayofweek)[
            ["purchase_per_buyer", "redeem_per_redeemer"]].median()
        weekday_medians = medians.loc[rows["日期"].dt.dayofweek].reset_index(drop=True)
        means = predicted.reset_index(drop=True)
        purchase_median = (means.pred_buyers.to_numpy()
                           * weekday_medians.purchase_per_buyer.to_numpy()
                           + means.pred_share_amt.to_numpy())
        redeem_median = (means.pred_redeemers.to_numpy()
                         * weekday_medians.redeem_per_redeemer.to_numpy())
        rows["赎回人均中位数申购"] = rows["v1申购"]
        rows["赎回人均中位数赎回"] = redeem_median
        rows["申购人均中位数申购"] = purchase_median
        rows["申购人均中位数赎回"] = rows["v1赎回"]
        rows["两侧人均中位数申购"] = purchase_median
        rows["两侧人均中位数赎回"] = redeem_median
        frames.append(rows)
        for weekday, values in medians.iterrows():
            fitted.append({"预测起点": origin, "星期": weekday + 1,
                           "申购人均中位数_分": values.purchase_per_buyer,
                           "赎回人均中位数_分": values.redeem_per_redeemer})
    comparison = (pd.concat(frames, ignore_index=True)
                  .sort_values(["日期", "预测起点"])
                  .drop_duplicates("日期", keep="last")
                  .sort_values("日期"))
    if len(comparison) != 388 or (comparison[[f"{m}{t}" for m in MODELS
                                                for t in ("申购", "赎回")]] <= 0).any().any():
        raise ValueError("Unexpected coverage or nonpositive forecast")
    summary = pd.DataFrame([
        item for scope, rows in (("全部唯一日期", comparison),
                                 ("较早十轮_2013年8月至2014年5月",
                                  comparison.loc[comparison["预测起点"] < "2014-05-31"]),
                                 ("最近三轮_2014年6至8月", comparison.loc[comparison["预测起点"] >= "2014-05-31"]))
        for item in evaluate(rows, scope)
    ])
    monthly = pd.DataFrame([
        {"预测月份": (origin + pd.Timedelta(days=1)).strftime("%Y-%m"), **item}
        for origin, rows in comparison.groupby("预测起点")
        for item in evaluate(rows, "")
    ]).drop(columns="范围")
    sensitivity = []
    for model in MODELS[1:]:
        months = monthly.pivot(index="预测月份", columns="模型", values="加权MAPE_pct")
        best_month = (months["v1"] - months[model]).idxmax()
        remaining = comparison.loc[(comparison["预测起点"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m")
                                   != best_month]
        scores = {item["模型"]: item for item in evaluate(remaining, "")}
        sensitivity.append({"模型": model, "剔除最大优势月份": best_month,
                            "剩余天数": len(remaining),
                            "v1加权MAPE_pct": scores["v1"]["加权MAPE_pct"],
                            "模型加权MAPE_pct": scores[model]["加权MAPE_pct"],
                            "较v1改善_百分点": scores["v1"]["加权MAPE_pct"]
                                              - scores[model]["加权MAPE_pct"]})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, table in (("逐日对照", comparison), ("汇总", summary),
                        ("分月对照", monthly), ("各期人均中位数", pd.DataFrame(fitted)),
                        ("剔除最佳月份敏感性", pd.DataFrame(sensitivity))):
        table.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(monthly.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(pd.DataFrame(sensitivity).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
