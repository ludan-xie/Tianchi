"""Compare the active-user amount distribution with the fixed four-week forecast."""
import numpy as np
import pandas as pd

from fund_flow_model import ORIGINS, OUTPUT, SOURCE, four_week_forecast


DEST = OUTPUT / "large_transactions"
AMOUNTS = {"主动申购": "direct_purchase_amt", "赎回": "total_redeem_amt"}
METRICS = ["人均金额_元", "中位数_元", "头部金额占比_pct", "头部贡献_元", "其余贡献_元"]


def summarize_users(raw, amount):
    active = raw.loc[raw[amount].gt(0), ["report_date", amount]].sort_values(
        ["report_date", amount], ascending=[True, False])
    group = active.groupby("report_date")[amount]
    k = (group.transform("size") + 9) // 10
    head = active.loc[group.cumcount().lt(k)].groupby("report_date")[amount]
    d = group.agg(["size", "sum", "median"])
    head_total = head.sum()
    daily = pd.DataFrame({
        "参与人数": d["size"], "头部人数": head.size(), "总金额_元": d["sum"] / 100,
        "人均金额_元": d["sum"] / (100 * d["size"]), "中位数_元": d["median"] / 100,
        "头部金额占比_pct": 100 * head_total / d["sum"],
        "头部贡献_元": head_total / (100 * d["size"]),
        "其余贡献_元": (d["sum"] - head_total) / (100 * d["size"]),
    })
    np.testing.assert_array_equal(daily["头部人数"], (daily["参与人数"] + 9) // 10)
    np.testing.assert_allclose(daily["人均金额_元"], daily["头部贡献_元"] + daily["其余贡献_元"])
    daily.index = pd.to_datetime(daily.index.astype(str), format="%Y%m%d")
    return daily.rename_axis("日期")


def compare_days(daily, model, label):
    target, unit, count = ("purchase", "purchase_per_buyer", "buyers") if label == "主动申购" else (
        "redeem", "redeem_per_redeemer", "redeemers")
    refs = pd.concat([four_week_forecast(daily, origin, METRICS) for origin in ORIGINS])
    assert model.index.equals(refs.index)
    d = daily.loc[refs.index].join(refs.add_prefix("四周参照_"))
    np.testing.assert_allclose(d["四周参照_人均金额_元"], model["pred_" + unit] / 100)
    np.testing.assert_array_equal(d["参与人数"], model["actual_" + count])
    np.testing.assert_allclose(d["人均金额_元"], model["actual_" + unit] / 100)
    d.insert(0, "业务", label)
    d["预测起点"] = model.origin
    d["阶段"] = model.phase.map({"validation": "验证", "test": "原留出测试"})
    d["总额预测误差_pct"] = 100 * (model["detail_" + target] / model["actual_" + target] - 1)
    d["总额绝对误差_pct"] = d["总额预测误差_pct"].abs()
    for name in ["人均金额", "中位数"]:
        d[name + "变化_pct"] = 100 * (d[name + "_元"] / refs[name + "_元"] - 1)
    d["头部占比变化_百分点"] = d["头部金额占比_pct"] - refs["头部金额占比_pct"]
    for name in ["头部贡献", "其余贡献"]:
        d[name + "变化_元"] = d[name + "_元"] - refs[name + "_元"]
    np.testing.assert_allclose(d["头部贡献变化_元"] + d["其余贡献变化_元"],
                               d["人均金额_元"] - refs["人均金额_元"])
    d["头部贡献变化较大"] = d["头部贡献变化_元"].abs() > d["其余贡献变化_元"].abs()
    d["两组变化同向"] = d["头部贡献变化_元"] * d["其余贡献变化_元"] > 0
    d["月内误差排名"] = d.groupby(d.index.month)["总额绝对误差_pct"].rank(
        ascending=False, method="first").astype(int)
    d["高误差日"] = d["月内误差排名"] <= 6
    return d.rename_axis("日期")


def main():
    raw = pd.read_csv(SOURCE, usecols=["user_id", "report_date", *AMOUNTS.values()], dtype="int64")
    assert not raw.duplicated(["user_id", "report_date"]).any()
    actuals = pd.read_csv(OUTPUT / "daily_actuals.csv", index_col="date", parse_dates=True)
    model = pd.read_csv(OUTPUT / "daily_comparison.csv", index_col="date", parse_dates=True)
    daily_tables, comparisons = [], []
    for label, amount in AMOUNTS.items():
        d = summarize_users(raw, amount)
        assert actuals.index.equals(d.index)
        np.testing.assert_allclose(d["总金额_元"], actuals[amount] / 100)
        comparisons.append(compare_days(d, model, label))
        daily_tables.append(d.assign(业务=label))
    daily = pd.concat(daily_tables)
    comparison = pd.concat(comparisons)
    high = comparison.loc[comparison["高误差日"]].sort_values(["业务", "预测起点", "月内误差排名"])
    assert len(high) == 36
    DEST.mkdir(parents=True, exist_ok=True)
    for filename, data in [("每日金额分布", daily), ("回测逐日诊断", comparison), ("高误差日明细", high)]:
        data.to_csv(DEST / (filename + ".csv"), encoding="utf-8-sig", float_format="%.6f")
    print(daily.groupby("业务")[["头部金额占比_pct", "中位数_元"]].median())
    print(comparison.groupby(["业务","高误差日"])[["头部贡献变化较大","两组变化同向"]].agg(["sum","size"]))
    print(high.groupby(["业务","阶段"])[["头部贡献变化较大","两组变化同向"]].sum())
    print(high.loc[high["月内误差排名"] == 1, ["业务","总额预测误差_pct","人均金额变化_pct","中位数变化_pct",
          "头部占比变化_百分点","头部贡献变化_元","其余贡献变化_元"]].to_string())


if __name__ == "__main__":
    main()
